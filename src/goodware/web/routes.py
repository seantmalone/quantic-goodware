"""Routes: the chat page, its JSON API, result views, samples, the access gate and /health.

Route table:

==========================  ======  ===========================================================
Path                        Method  Purpose
==========================  ======  ===========================================================
``/``                       GET     chat page (thread rebuilt from the session transcript)
``/access``                 GET     form to paste the access key (open)
``/access``                 POST    check the key, set the access cookie, redirect (open)
``/health``                 GET     status, model version, git commit (open, no AI call)
``/api/chat``               POST    ``{message, attachments?}`` -> agent ``TurnResult`` dict
``/api/upload``             POST    multipart CSV ``file`` -> ``{file_id, filename, rows, ...}``
``/api/record``             POST    a pasted JSON record -> stored one-row upload + record_ref
``/api/samples/<name>``     POST    copy a bundled sample CSV into the session as an upload
``/samples/<name>``         GET     download a bundled sample CSV or example record JSON
``/api/predict``            POST    ``predict_record`` without the AI model (record/record_ref)
``/api/session/new``        POST    forget this session's data and start a new one
``/api/admin/fault``        POST    arm a one-shot tool failure (``X-Admin-Token``; else 404)
``/results/<id>``           GET     HTML view of a stored result (owner session only)
``/results/<id>.csv``       GET     per-row CSV download (owner session only)
==========================  ======  ===========================================================
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import shutil
from typing import Any

import pandas as pd
from flask import (
    Blueprint,
    current_app,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
)

from goodware.data.schema import BY_NAME, INPUT_COLUMNS
from goodware.data.validation import RecordValidationError, validate_record
from goodware.tools import StoreError, UploadInfo, UploadRejected, list_examples, new_session_id
from goodware.tools.store import RESULT_ID_RE, SESSION_ID_RE

from . import transcript
from .access import (
    COOKIE_NAME,
    QUERY_PARAM,
    cookie_value,
    is_authorised,
    safe_next,
    token_matches,
    url_without_token,
)
from .app import context, error_response, session_tag, wants_json
from .samples import MIN_ACCURACY_PLACEHOLDER, available_presets, list_samples, sample_path

log = logging.getLogger("goodware.web")

bp = Blueprint("web", __name__)

OPEN_ENDPOINTS = {"static", "web.health", "web.access_form", "web.access_submit"}
ACCESS_COOKIE_MAX_AGE = 30 * 24 * 3600
PAGE_SIZE = 50
UPLOAD_STATUS = {"file_too_large": 413, "too_many_rows": 413, "not_csv": 415}

# --- access gate ---------------------------------------------------------------------


def _set_access_cookie(response) -> None:
    ctx = context()
    response.set_cookie(
        COOKIE_NAME,
        cookie_value(current_app.secret_key, ctx.settings.access_token),  # type: ignore[arg-type]
        max_age=ACCESS_COOKIE_MAX_AGE,
        httponly=True,
        samesite="Lax",
        secure=ctx.production,
        path="/",
    )


def _access_denied(error: str | None = None):
    if wants_json():
        response = jsonify(
            {
                "ok": False,
                "error": {
                    "code": "access_required",
                    "message": "A valid access token is required (cookie or Bearer header).",
                },
            }
        )
        response.status_code = 401
        response.headers["WWW-Authenticate"] = 'Bearer realm="goodware"'
        return response
    page = render_template("access.html", next_url=url_without_token(request), error=error)
    return page, 401


def enforce_access():
    """Before-request hook: let open routes through; otherwise require the access token."""
    ctx = context()
    token = ctx.settings.access_token
    if not token or request.endpoint in OPEN_ENDPOINTS:
        return None
    if request.method == "GET" and QUERY_PARAM in request.args:
        if token_matches(token, request.args.get(QUERY_PARAM)):
            response = redirect(url_without_token(request), code=303)
            _set_access_cookie(response)
            return response
        return _access_denied("That access key is not valid.")
    if is_authorised(request, secret_key=current_app.secret_key, token=token):  # type: ignore[arg-type]
        return None
    return _access_denied()


@bp.get("/access")
def access_form():
    ctx = context()
    next_url = safe_next(request.args.get("next"))
    token = ctx.settings.access_token
    if not token or is_authorised(request, secret_key=current_app.secret_key, token=token):  # type: ignore[arg-type]
        return redirect(next_url, code=303)
    return render_template("access.html", next_url=next_url, error=None), 401


@bp.post("/access")
def access_submit():
    ctx = context()
    token = ctx.settings.access_token
    next_url = safe_next(request.form.get("next"))
    if not token:
        return redirect(next_url, code=303)
    ip = request.remote_addr or "unknown"
    if ctx.limiter.hit([("access_ip", ip, 10)]) is not None:
        return render_template(
            "access.html", next_url=next_url, error="Too many attempts. Wait a minute."
        ), 429
    if token_matches(token, request.form.get("token")):
        response = redirect(next_url, code=303)
        _set_access_cookie(response)
        return response
    return render_template(
        "access.html", next_url=next_url, error="That access key is not valid."
    ), 401


# --- sessions and limits ---------------------------------------------------------------


def session_id() -> str:
    """The caller's session id, created on first use; touching it keeps it alive."""
    sid = session.get("sid")
    if not isinstance(sid, str) or not SESSION_ID_RE.match(sid):
        sid = new_session_id()
        session.clear()
        session["sid"] = sid
        session.permanent = True
    context().store.session_dir(sid)
    g.session_id = sid
    return sid


def _rate_limit(kind: str):
    """Return an error response when the caller is over a limit, else None."""
    ctx = context()
    s = ctx.settings
    sid = session_id()
    ip = request.remote_addr or "unknown"
    if kind == "chat":
        checks = [("chat", sid, s.rate_chat_per_min), ("chat_ip", ip, s.rate_chat_ip_per_min)]
        what = "chat messages"
    else:
        checks = [
            ("upload", sid, s.rate_upload_per_min),
            ("upload_ip", ip, s.rate_upload_ip_per_min),
        ]
        what = "upload or prediction requests"
    wait = ctx.limiter.hit(checks)
    if wait is None:
        return None
    seconds = max(1, math.ceil(wait))
    response = error_response(
        429,
        "rate_limited",
        f"Too many {what} in the last minute. Please wait {seconds} seconds and try again.",
        retry_after_seconds=seconds,
    )
    response.headers["Retry-After"] = str(seconds)
    return response


def _json_body() -> Any:
    return request.get_json(silent=True)


def _upload_payload(info: UploadInfo, **extra: Any) -> dict[str, Any]:
    return {
        "ok": True,
        "file_id": info.file_id,
        "filename": info.filename,
        "rows": info.rows,
        "has_label": info.has_label,
        "size_bytes": info.size_bytes,
        **extra,
    }


def _save_upload(sid: str, filename: str, data: bytes, **extra: Any):
    try:
        info = context().store.save_upload(sid, filename, data)
    except UploadRejected as exc:
        return error_response(UPLOAD_STATUS.get(exc.code, 422), exc.code, exc.message)
    log.info(
        "upload %s",
        json.dumps({"file_id": info.file_id, "rows": info.rows, "has_label": info.has_label}),
    )
    return jsonify(_upload_payload(info, **extra))


# --- pages -------------------------------------------------------------------------------


@bp.get("/")
def chat_page():
    ctx = context()
    sid = session_id()
    s = ctx.settings
    presets = [
        {
            "key": p.key,
            "label": p.label,
            "hint": p.hint,
            "prompt": p.prompt,
            "sample": p.sample or "",
            "asks_min_accuracy": p.asks_min_accuracy,
            "placeholder": MIN_ACCURACY_PLACEHOLDER,
        }
        for p in available_presets(s.samples_dir, s.resolved_examples_dir)
    ]
    return render_template(
        "chat.html",
        transcript=transcript.load_turns(ctx.store, sid),
        uploads=[u.to_dict() for u in ctx.store.list_uploads(sid)],
        presets=presets,
        samples=list_samples(s.samples_dir),
        examples=list_examples(s.resolved_examples_dir),
        max_message_chars=s.max_message_chars,
        llm_configured=ctx.llm_configured,
        threshold=ctx.model.info.threshold,
    )


@bp.get("/health")
def health():
    ctx = context()
    info = ctx.model.info
    return jsonify(
        {
            "status": "ok",
            "model_version": info.model_version,
            "model_name": info.model_name,
            "threshold": float(info.threshold),
            "git_commit": ctx.settings.git_sha,
            "llm_configured": bool(ctx.llm_configured),
            "llm_model": ctx.llm_model,
            "started_at": ctx.started_at,
        }
    )


# --- chat --------------------------------------------------------------------------------


@bp.post("/api/chat")
def api_chat():
    ctx = context()
    s = ctx.settings
    data = _json_body()
    if not isinstance(data, dict):
        return error_response(400, "invalid_json", "Send a JSON object: {message, attachments}.")
    message = data.get("message", "")
    attachments = data.get("attachments") or []
    if not isinstance(message, str):
        return error_response(400, "invalid_message", "message must be a string.")
    if len(message) > s.max_message_chars:
        return error_response(
            400,
            "message_too_long",
            f"The message is {len(message):,} characters; the limit is "
            f"{s.max_message_chars:,}. Paste long records with “Paste a record” or upload a CSV.",
        )
    if not isinstance(attachments, list) or not all(isinstance(a, str) for a in attachments):
        return error_response(400, "invalid_attachments", "attachments must be a list of file ids.")
    if len(attachments) > s.max_attachments:
        return error_response(
            400, "too_many_attachments", f"Attach at most {s.max_attachments} files per message."
        )
    if not message.strip() and not attachments:
        return error_response(400, "empty_message", "Type a message or attach a file.")
    limited = _rate_limit("chat")
    if limited:
        return limited
    sid = session_id()
    attached = []
    for fid in dict.fromkeys(attachments):
        try:
            attached.append(ctx.store.upload_info(sid, fid).to_dict())
        except StoreError:
            return error_response(
                400, "unknown_file", f"Attachment {fid[:40]!r} is not a file in this session."
            )
    turn = ctx.agent.run_turn(sid, message, [a["file_id"] for a in attached]).to_dict()
    transcript.append_turn(
        ctx.store,
        sid,
        user_text=message,
        attachments=[
            {k: a[k] for k in ("file_id", "filename", "rows", "has_label")} for a in attached
        ],
        turn=turn,
    )
    return jsonify(turn)


# --- uploads, records, samples ------------------------------------------------------------


@bp.post("/api/upload")
def api_upload():
    limited = _rate_limit("upload")
    if limited:
        return limited
    sid = session_id()
    file = request.files.get("file")
    if file is None or not file.filename:
        return error_response(400, "no_file", "Choose a CSV file to upload (form field 'file').")
    if not file.filename.lower().endswith(".csv"):
        return error_response(
            415, "unsupported_type", "Only .csv files can be uploaded (comma-separated text)."
        )
    return _save_upload(sid, file.filename, file.read())


def _record_csv(record: dict[str, Any]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(INPUT_COLUMNS)
    row = []
    for name in INPUT_COLUMNS:
        value = record[name]
        kind = BY_NAME[name].kind
        if kind == "text":
            row.append(value)
        elif kind == "int":
            row.append(str(int(value)))
        else:
            row.append(repr(float(value)))
    writer.writerow(row)
    return buf.getvalue().encode()


@bp.post("/api/record")
def api_record():
    limited = _rate_limit("upload")
    if limited:
        return limited
    sid = session_id()
    data = _json_body()
    if isinstance(data, dict) and set(data) == {"record"}:
        data = data["record"]
    if not isinstance(data, dict):
        return error_response(
            400, "invalid_json", "Paste one JSON object with the 27 input fields of a record."
        )
    try:
        validate_record(data)
    except RecordValidationError as exc:
        p = exc.problems
        return error_response(
            422,
            "invalid_record",
            f"The record does not match the schema: {exc}",
            missing=p.missing,
            unexpected=p.unexpected,
            type_errors=p.type_errors,
            label_supplied=p.label_supplied,
        )
    response = _save_upload(sid, "pasted_record.csv", _record_csv(data))
    if response.status_code != 200:
        return response
    payload = response.get_json()
    payload["record_ref"] = f"file:{payload['file_id']}#1"
    return jsonify(payload)


@bp.post("/api/samples/<name>")
def api_sample(name: str):
    s = context().settings
    path = sample_path(s.samples_dir, name)
    if path is None:
        return error_response(404, "unknown_sample", f"There is no bundled sample named {name!r}.")
    limited = _rate_limit("upload")
    if limited:
        return limited
    return _save_upload(session_id(), name, path.read_bytes(), sample=name)


@bp.get("/samples/<name>")
def download_sample(name: str):
    s = context().settings
    path = sample_path(s.samples_dir, name)
    if path is not None:
        return send_file(path, mimetype="text/csv", as_attachment=True, download_name=name)
    stem = name.removesuffix(".json")
    if name.endswith(".json") and stem in list_examples(s.resolved_examples_dir):
        return send_file(
            s.resolved_examples_dir / name,
            mimetype="application/json",
            as_attachment=True,
            download_name=name,
        )
    return error_response(404, "unknown_sample", f"There is no bundled file named {name!r}.")


# --- direct model route -------------------------------------------------------------------


@bp.post("/api/predict")
def api_predict():
    data = _json_body()
    if not isinstance(data, dict) or not data:
        return error_response(
            400,
            "invalid_json",
            'Send a JSON object: a record, {"record": {...}} or {"record_ref": "..."}.',
        )
    limited = _rate_limit("upload")
    if limited:
        return limited
    args = data if set(data) <= {"record", "record_ref"} else {"record": data}
    outcome = context().dispatcher.dispatch(session_id(), "predict_record", args)
    if outcome.ok:
        return jsonify(outcome.result)
    status = 500 if outcome.error and outcome.error.get("code") == "tool_failure" else 422
    return jsonify(outcome.result), status


# --- session and admin --------------------------------------------------------------------


@bp.post("/api/session/new")
def api_new_session():
    ctx = context()
    old = session.get("sid")
    if isinstance(old, str) and SESSION_ID_RE.match(old):
        shutil.rmtree(ctx.store.sessions_dir / old, ignore_errors=True)
    session.clear()
    session_id()
    return jsonify({"ok": True})


@bp.post("/api/admin/fault")
def api_admin_fault():
    ctx = context()
    expected = ctx.settings.admin_token
    if not expected or not token_matches(expected, request.headers.get("X-Admin-Token")):
        return error_response(404, "not_found", "Not found.")
    sid = session_id()
    ctx.store.set_fail_next_tool(sid, True)
    log.warning("fault_armed %s", json.dumps({"session": session_tag(sid)}))
    return jsonify({"ok": True, "armed": True, "message": "The next tool call will fail."})


# --- results ------------------------------------------------------------------------------

FILTERS = {
    "batch": [
        ("all", "All rows", None),
        ("malware", "Predicted malware", ("predicted_class", "malware")),
        ("goodware", "Predicted goodware", ("predicted_class", "goodware")),
        ("invalid", "Invalid", ("status", "invalid")),
    ],
    "evaluation": [
        ("all", "All rows", None),
        ("FN", "False negatives", ("outcome", "FN")),
        ("FP", "False positives", ("outcome", "FP")),
        ("TP", "True positives", ("outcome", "TP")),
        ("TN", "True negatives", ("outcome", "TN")),
        ("invalid", "Invalid", ("status", "invalid")),
    ],
}

COLUMN_LABELS = {
    "row": "Row",
    "sha1": "SHA1",
    "status": "Status",
    "true_label": "True label",
    "true_class": "True class",
    "predicted_class": "Predicted class",
    "predicted_code": "Predicted code",
    "malware_score": "Model score",
    "outcome": "Outcome",
    "reason": "Reason",
    "source": "Source",
}


def _filter_counts(kind: str, summary: dict[str, Any]) -> dict[str, int | None]:
    if kind == "batch":
        c = summary.get("counts", {})
        return {
            "all": c.get("total"),
            "malware": c.get("malware"),
            "goodware": c.get("goodware"),
            "invalid": c.get("invalid"),
        }
    samples = summary.get("samples", {})
    return {
        "all": samples.get("total"),
        "FN": summary.get("fn"),
        "FP": summary.get("fp"),
        "TP": summary.get("tp"),
        "TN": summary.get("tn"),
        "invalid": samples.get("invalid"),
    }


@bp.get("/results/<name>")
def result_view(name: str):
    ctx = context()
    sid = session_id()
    is_csv = name.endswith(".csv")
    result_id = name.removesuffix(".csv")
    if not RESULT_ID_RE.match(result_id):
        return error_response(404, "unknown_result", "No such result in this session.")
    try:
        if is_csv:
            path = ctx.store.result_csv_path(sid, result_id)
            return send_file(
                path, mimetype="text/csv", as_attachment=True, download_name=f"{result_id}.csv"
            )
        stored = ctx.store.load_result(sid, result_id)
        table = pd.read_csv(
            ctx.store.result_csv_path(sid, result_id),
            dtype=str,
            keep_default_na=False,
            na_filter=False,
        )
    except StoreError:
        return error_response(404, "unknown_result", "No such result in this session.")

    kind = stored.get("kind", "")
    summary = stored.get("summary", {})
    filters = FILTERS.get(kind, [])
    show = request.args.get("show", "all")
    if show not in {key for key, _, _ in filters}:
        show = "all"
    for key, _, rule in filters:
        if key == show and rule is not None:
            column, value = rule
            table = table[table[column] == value] if column in table else table.iloc[0:0]
    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1
    total = len(table)
    pages = max(1, math.ceil(total / PAGE_SIZE))
    page = min(page, pages)
    rows = table.iloc[(page - 1) * PAGE_SIZE : page * PAGE_SIZE].to_dict("records")
    columns = [c for c in table.columns if c != "predicted_code"]
    return render_template(
        "result.html",
        result_id=result_id,
        kind=kind,
        summary=summary,
        created_at=stored.get("created_at"),
        filters=filters,
        filter_counts=_filter_counts(kind, summary) if filters else {},
        show=show,
        rows=rows,
        columns=columns,
        column_labels=COLUMN_LABELS,
        page=page,
        pages=pages,
        total=total,
        page_size=PAGE_SIZE,
    )
