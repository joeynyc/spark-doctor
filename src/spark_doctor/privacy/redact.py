from __future__ import annotations

import functools
import getpass
import ipaddress
import os
import re
import socket
from collections.abc import Callable
from typing import Any

from ..models import ScanReport


REDACTION_RE = re.compile(r"(<redacted:[a-z0-9_]+>)")
SECRET_NAMES = (
    # `/etc/passwd:/etc/passwd` is a mount, not an assignment.
    r"(?:[A-Za-z0-9]+[_-])*(?:api[_-]?key|(?:secret|master)[_-]?key|(?:pg)?password|(?<!/)passwd|passphrase|"
    r"mysql[_-]pwd|(?:client)?secret|(?:access|auth|refresh)?token|aws[_-]secret[_-]access[_-]key)"
)
SHELL_WORD_PART = r'''(?:"(?:\\.|[^"\\])*"|'[^']*'|\\.|[^\s'"\\])'''
_QUOTED_ITEM = r"""(?:'[^'\r\n]*'|"[^"\r\n]*")"""
# A list of quoted keys, or JSON escaped inside a shell string, counts as one value.
SECRET_VALUE = (
    rf"(?:\[[ \t]*{_QUOTED_ITEM}(?:[ \t]*,[ \t]*{_QUOTED_ITEM})*[ \t]*\]{SHELL_WORD_PART}*"
    rf'|\\"[^"\r\n]*"{SHELL_WORD_PART}*|{SHELL_WORD_PART}+)'
)
SECRET_RE = re.compile(
    rf"'(?P<single_prefix>(?:--)?{SECRET_NAMES}=)[^']*'{SHELL_WORD_PART}*"
    rf'|"(?P<double_prefix>(?:--)?{SECRET_NAMES}=)(?:\\.|[^"\\])*"{SHELL_WORD_PART}*'
    # `--api-key= --model x` is an empty value, so the next option is not its value.
    rf"|(?P<prefix>(?<![\w-])(?:-{{0,2}}{SECRET_NAMES}\\?['\"]?[ \t]*(?::[ \t]*|=(?:[ \t]+(?!-))?)"
    rf"|--?{SECRET_NAMES}[ \t]+(?!--))){SECRET_VALUE}",
    re.IGNORECASE,
)
# The value when the whole match sits inside a quoted shell argument: it ends with that argument.
# shlex.join writes an apostrophe inside single quotes as '"'"'. The value must run up to a quote that
# can end an argument; anything else keeps the wider match, which hides more.
VALUE_IN_QUOTES = {
    "'": re.compile(r"""(?>(?:\\"[^"'\r\n]*"|"(?:'"'"'|[^"'])*"|'"'"'|\\[^']|[^\s'])+)(?='(?:\s|$))"""),
    '"': re.compile(r"""(?>(?:\\"[^"\r\n]*\\"|\\.|'[^'"]*'|[^\s"\\])+)(?="(?:\s|$))"""),
}
_QUOTE_LOOKBACK = 4096
# vLLM accepts several keys after one --api-key; elsewhere the next word is an ordinary argument.
VLLM_EXTRA_KEYS_RE = re.compile(
    rf"((?<![\w-])--api[_-]key[ \t]+<redacted:secret>)(?:[ \t]+(?![-;&|<>]){SHELL_WORD_PART}+)+"
)
SECRET_KEY_RE = re.compile(rf"(?:{SECRET_NAMES}|authorization)", re.IGNORECASE)
# The second lookbehind covers a path glued to a short option, as in `docker run -v/home/other:/x`.
HOME_PATH_RE = re.compile(r'''(?:(?<!\w)|(?<=[\s"']-[A-Za-z]))/(?:home|Users)/[^/\s"'<>:;,()]+''')


TOKEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "<redacted:hf_token>"),
    (re.compile(r"\bnvapi-[A-Za-z0-9_\-]{20,}\b"), "<redacted:ngc_token>"),
    (re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "<redacted:github_token>"),
    (re.compile(r"(?i)(authorization\\?['\"]?[ \t]*[:=][ \t]*\\?['\"]?(?:Basic|Bearer|Token)[ \t]+)[^\s'\"<>,\\]+"),
     r"\1<redacted:token>"),
    (re.compile(r"(?i)(?<![\w-])(Bearer)\s+(?!--)[A-Za-z0-9_\-\.=+/~]{12,}"), r"\1 <redacted:token>"),
    # No slash here: file paths often follow the word "token".
    (re.compile(r"(?i)(?<![\w-])(Token)\s+(?!--)[A-Za-z0-9_\-\.=]{12,}"), r"\1 <redacted:token>"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "<redacted:aws_key>"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"), "<redacted:jwt>"),
    # Listed prefixes only, so names such as `sk-hynix-...` stay readable.
    (re.compile(r"\bsk-(?:(?:proj|svcacct|admin|None|ant|or)-[A-Za-z0-9_-]{20,}|[A-Za-z0-9]{20,}\b)"),
     "<redacted:sk_token>"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
     "<redacted:private_key>"),
]

# The lookbehind pins matches to the start of a scheme so long dotted runs are scanned once.
URL_USERINFO_RE = re.compile(
    r"(?<![\w+.-])([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:'\"<>]*:[^\s/'\"<>]*@"
)
USER_CREDENTIAL_RE = re.compile(
    rf"(?P<prefix>(?<![\w-])(?:-[uU](?:[ \t]+|=)?|-[A-Za-z]{{1,6}}[uU][ \t]+|--(?:proxy-)?user(?:[ \t]+|=))(?!-))"
    rf"(?P<value>{SHELL_WORD_PART}+)"
)
UID_GID_RE = re.compile(r"\d+:\d+")
# Stops at shell separators so a following `docker run -p 8000:8000` keeps its port mapping.
# Separators inside quotes belong to the password. The atomic, bounded group for global options
# (`docker --config DIR login`) keeps hostile text from forcing rescans.
DOCKER_LOGIN_RE = re.compile(
    r"(?<![\w-])docker(?>(?:[ \t]+-[\w-]{1,40}(?:(?:=|[ \t]+(?!-|login\b))[^\s'\"\\;&|]{1,200})?){0,8})[ \t]+login\b"
    r"""(?:"(?:\\[^\r\n]|[^"\\\r\n])*"|'[^'\r\n]*'|\\[^\r\n]|[^\r\n;&|\\])*"""
)
DOCKER_PASSWORD_RE = re.compile(
    rf"(?P<prefix>(?<![\w-])-p(?:[ \t]+|=)?)(?!-)(?P<value>{SHELL_WORD_PART}+)"
)
PASSWORD_STDIN_RE = re.compile(
    rf"(?P<prefix>(?<![\w-])(?:echo|printf)(?:[ \t]+-[A-Za-z]+)*[ \t]+)"
    rf"(?P<value>{SHELL_WORD_PART}+)(?P<tail>[ \t]*\|[ \t]*(?:sudo[ \t]+)?docker[ \t]+login\b)"
)
# Git remotes on public hosts and systemd instances such as user@1000.service are not addresses.
EMAIL_RE = re.compile(
    r"(?<![\w.%+-])(?!git@(?:github\.com|gitlab\.com|bitbucket\.org|hf\.co)(?![\w-]))"
    r"(?![\w.-]+@(?:\d+|tty\w+)\.(?:service|slice|scope|socket|timer|mount)(?![\w-]))"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"
)

# Dotted quads glued to version syntax (v1.2.3.4, ==1.2.3.4, 1.2.3.4-1, 1.2.3.4+cu) are versions.
# A dash between two quads is an address range.
IPV4_CANDIDATE_RE = re.compile(
    r"(?:(?<![\w.+\-])(?<!==)|(?<=\.\d-)|(?<=\.\d\d-)|(?<=\.\d{3}-))(?:\d{1,3}\.){3}\d{1,3}"
    r"(?![\w+]|-(?!(?:\d{1,3}\.){3}\d)|\.\d)"
)
# `-v 10.0.0.5` is a verbose flag followed by an address, not a version.
VERSION_CONTEXT_RE = re.compile(r"(?:(?<![\w-])v|\bversion)[ \t]*[:=]?[ \t]*$", re.IGNORECASE)
FOUR_PART_VERSION_RE = re.compile(r"\d+(?:\.\d+){3}")
PRIVATE_IPV4_NETWORKS = tuple(
    ipaddress.IPv4Network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8")
)
# An account or machine named after a model server identifies nobody, and the rules match on these words.
PRODUCT_NAMES = frozenset({"vllm", "sglang", "ollama", "comfyui", "litellm"})
# `\w` covers `_`; `.` stays allowed on the right of a host so FQDNs such as `spark-1a2b.local` are caught.
IDENTIFIER_LEFT = r"(?<!\w)(?<!\w[-./])"
USER_RIGHT = r"(?!\w)(?![-./]\w)"
HOST_RIGHT = r"(?!\w)(?![-/]\w)"

# systemd names USB network adapters after their MAC address, e.g. `enxa1b2c3d4e5f6`.
MAC_RE = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b|(?<=\b(?:en|wl)x)[0-9a-f]{12}\b")
IPV6_CANDIDATE_RE = re.compile(
    r"(?<!\w)[0-9A-Fa-f:.]+(?:%[A-Za-z0-9_.~-]+)?"
)
RDMA_GUID_LABEL = r"(?:node|port|system[ _-]*image)[ _-]*guid"
HARDWARE_KEY_RE = re.compile(
    rf"(?:serial(?:[ _-]*number)?|(?:gpu[ _-]*)?uuid|{RDMA_GUID_LABEL})", re.IGNORECASE
)
HARDWARE_LINE_RE = re.compile(
    rf"^([ \t|+`?\-\u2500-\u257f]*(?:serial(?:[ _-]*number)?|uuid|{RDMA_GUID_LABEL})[ \t]*:[ \t]*)[^ \t\r\n][^\r\n]*",
    re.IGNORECASE | re.MULTILINE,
)
GPU_UUID_RE = re.compile(
    r"\b(?:MIG-)?(?:GPU-|MIG-)[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)
USB_SERIAL_RE = re.compile(r"(\busb [\d.-]+: SerialNumber: )[^\r\n]+")


def _replace_unredacted(
    text: str, pattern: re.Pattern[str], replacement: str | Callable[[re.Match[str]], str],
) -> str:
    # Redaction runs again at export; existing placeholders must survive unchanged.
    return "".join(
        part if index % 2 else pattern.sub(replacement, part)
        for index, part in enumerate(REDACTION_RE.split(text))
    )


def _redact_ipv6(match: re.Match[str]) -> str:
    candidate = match.group().rstrip(".")
    if ":" not in candidate:
        return match.group()
    # Validate the boundary here so malformed long tokens cannot force regex backtracking.
    following = match.string[match.end():match.end() + 1]
    if following and (following.isalnum() or following == "_"):
        return match.group()
    # Try the complete address first; colons can also be label separators, ports, or prose.
    starts = (0, 1) if candidate.startswith(":") else (0,)
    ends = (len(candidate), len(candidate) - 1) if candidate.endswith(":") else (len(candidate),)
    for start in starts:
        for end in ends:
            address = candidate[start:end]
            _, _, port = address.rpartition(":")
            host_ends = [end]
            if port.isdecimal() and len(port) <= 5 and int(port) <= 65535:
                host_ends.append(end - len(port) - 1)
            for host_end in host_ends:
                try:
                    ipaddress.IPv6Address(candidate[start:host_end])
                except ValueError:
                    continue
                return match.group()[:start] + "<redacted:ipv6>" + match.group()[host_end:]
    return match.group()


def _secret_end(match: re.Match[str]) -> int:
    """End of the value. Inside a quoted argument the pattern can take the closing quote for an
    opening one and swallow the arguments after it, or stop at an escaped apostrophe."""
    if match.lastgroup != "prefix":
        return match.end()
    ends: list[int] = []
    before = match.string[max(0, match.start() - _QUOTE_LOOKBACK):match.start()]
    for quote, value in VALUE_IN_QUOTES.items():
        opened = before.rfind(quote)
        if (
            opened >= 0 and quote not in match["prefix"] and before.count(quote) % 2
            and (opened == 0 or before[opened - 1] in " \t\n=")
        ):
            inner = value.match(match.string, match.end("prefix"))
            if inner:
                ends.append(inner.end())
    return min(ends, default=match.end())


def _redact_secrets(text: str) -> str:
    out: list[str] = []
    position = 0
    while match := SECRET_RE.search(text, position):
        quote = {"single_prefix": "'", "double_prefix": '"'}.get(match.lastgroup, "")
        out += (text[position:match.start()], f"{quote}{match[match.lastgroup]}<redacted:secret>{quote}")
        position = _secret_end(match)
    out.append(text[position:])
    return "".join(out)


def _redact_user_credential(match: re.Match[str]) -> str:
    value = match.group("value")
    # `-u`/`--user` without a password, or a `uid:gid` pair (docker run -u 1000:1000), carries no secret.
    if ":" not in value or UID_GID_RE.fullmatch(value):
        return match.group()
    return f"{match.group('prefix')}<redacted:secret>"


def _redact_docker_login(match: re.Match[str]) -> str:
    return DOCKER_PASSWORD_RE.sub(r"\g<prefix><redacted:secret>", match.group())


def _redact_ipv4(match: re.Match[str]) -> str:
    try:
        address = ipaddress.IPv4Address(match.group())
    except ValueError:
        return match.group()
    # Bind-all, multicast, netmasks and broadcast identify no host and are useful diagnostics.
    if address.is_unspecified or address.is_multicast or address.is_reserved:
        return match.group()
    if VERSION_CONTEXT_RE.search(match.string, max(0, match.start() - 16), match.start()):
        return match.group()
    if any(address in network for network in PRIVATE_IPV4_NETWORKS):
        return "<redacted:private_ip>"
    return "<redacted:ip>"


def _current_identifiers() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        out["user"] = getpass.getuser()
    except (ImportError, KeyError, OSError):
        pass
    try:
        out["host"] = socket.gethostname()
    except OSError:
        pass
    if sudo_user := os.environ.get("SUDO_USER"):
        out["sudo_user"] = sudo_user
    out["home"] = os.path.expanduser("~")
    return out


def redact_text(
    text: str,
    *,
    include_network_identifiers: bool = False,
    identifiers: dict[str, str] | None = None,
) -> str:
    ids = identifiers if identifiers is not None else _current_identifiers()

    # One pass keeps closing shell quotes and embedded placeholders inside their value.
    text = _redact_secrets(text)
    if "vllm" in text:
        text = VLLM_EXTRA_KEYS_RE.sub(r"\1", text)
    text = DOCKER_LOGIN_RE.sub(_redact_docker_login, text)
    text = PASSWORD_STDIN_RE.sub(r"\g<prefix><redacted:secret>\g<tail>", text)
    text = _replace_unredacted(text, URL_USERINFO_RE, r"\1<redacted:credentials>@")
    text = _replace_unredacted(text, USER_CREDENTIAL_RE, _redact_user_credential)
    for pattern, replacement in TOKEN_PATTERNS:
        text = _replace_unredacted(text, pattern, replacement)
    text = _replace_unredacted(text, HARDWARE_LINE_RE, r"\1<redacted:hardware_id>")
    text = _replace_unredacted(text, USB_SERIAL_RE, r"\1<redacted:hardware_id>")
    text = _replace_unredacted(text, GPU_UUID_RE, "<redacted:hardware_id>")
    text = _replace_unredacted(text, EMAIL_RE, "<redacted:email>")

    home = re.escape(ids.get("home", "").rstrip("/"))
    if home:
        # /home/joe must not match inside /home/joeann, nor /root inside /rootfs.
        text = _replace_unredacted(text, re.compile(rf"{home}(?![\w-]|\.\w)"), "<redacted:home>")
    text = _replace_unredacted(text, HOME_PATH_RE, "<redacted:home>")
    if home:
        # What is left is a neighbour such as /data/joe-old, whose start still names the user.
        text = _replace_unredacted(text, re.compile(rf"{home}(?!\w)"), "<redacted:home>")
    for user in (ids.get("user"), ids.get("sudo_user")):
        if user and len(user) >= 2 and user.lower() not in PRODUCT_NAMES:
            pattern = re.compile(rf"{IDENTIFIER_LEFT}{re.escape(user)}{USER_RIGHT}")
            text = _replace_unredacted(text, pattern, "<redacted:user>")
    for host in (ids.get("host"), ids.get("source_host")):
        if host and len(host) >= 2 and host.lower() not in PRODUCT_NAMES:
            name = re.escape(host)
            # Before a slash only a URL host counts; `<host>/image:tag` may be an image name.
            pattern = re.compile(rf"{IDENTIFIER_LEFT}{name}{HOST_RIGHT}|(?:(?<=://)|(?<=@)){name}(?=/)")
            text = _replace_unredacted(text, pattern, "<redacted:host>")

    if not include_network_identifiers:
        # IPv4-mapped and expanded IPv6 addresses overlap the IPv4/MAC patterns.
        text = _replace_unredacted(text, IPV6_CANDIDATE_RE, _redact_ipv6)
        text = _replace_unredacted(text, IPV4_CANDIDATE_RE, _redact_ipv4)
        text = _replace_unredacted(text, MAC_RE, "<redacted:mac>")

    return text


def redact_obj(
    obj: Any,
    include_network_identifiers: bool = False,
    identifiers: dict[str, str] | None = None,
    schema_keys: frozenset[str] = frozenset(),
    values_are_versions: bool = False,
) -> Any:
    if identifiers is None:
        identifiers = _current_identifiers()
    if isinstance(obj, str):
        return redact_text(
            obj,
            include_network_identifiers=include_network_identifiers,
            identifiers=identifiers,
        )
    if isinstance(obj, (list, tuple)):
        items = (redact_obj(x, include_network_identifiers, identifiers, schema_keys) for x in obj)
        return list(items) if isinstance(obj, list) else tuple(items)
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and SECRET_KEY_RE.fullmatch(k) and v is not None:
                value: Any = "<redacted:secret>"
            elif isinstance(k, str) and HARDWARE_KEY_RE.fullmatch(k) and v is not None:
                value = "<redacted:hardware_id>"
            elif (
                isinstance(v, str) and FOUR_PART_VERSION_RE.fullmatch(v)
                and (values_are_versions or str(k).lower().endswith("version"))
            ):
                value = v
            else:
                value = redact_obj(
                    v, include_network_identifiers, identifiers, schema_keys, values_are_versions=k == "packages"
                )
            # A user or host named like a key (`arch`, `python`) must not rename it: rules look keys up.
            if isinstance(k, str) and k not in schema_keys and k not in identifiers.values():
                k = redact_text(k, include_network_identifiers=include_network_identifiers, identifiers=identifiers)
            # Distinct keys can redact to the same placeholder; the last one wins.
            out[k] = value
        return out
    return obj


@functools.cache
def _report_schema_keys() -> frozenset[str]:
    # A username or hostname equal to a field name (e.g. `docker`) must not rename report fields.
    schema = ScanReport.model_json_schema()
    models = [schema, *schema["$defs"].values()]
    return frozenset(name for model in models for name in model["properties"])


# Fields that hold Spark Doctor's own words. A user or host name that is an ordinary word (`high`,
# `docker`) must not change them: that breaks suggested commands and fails validation.
_OWN_WORDS = {
    "findings": (
        "rule_id", "title", "severity", "confidence", "explanation", "recommended_actions",
        "fix_commands", "escalation_actions", "source_note",
    ),
    "log_evidence": ("source", "signal"),
    "collector_statuses": ("name",),
    "processes": ("detected_backend",),
}


def redact_report(report: ScanReport, *, include_network_identifiers: bool = False) -> ScanReport:
    """Return a new ScanReport with redacted content."""
    data = report.model_dump(mode="json")
    identifiers = _current_identifiers()
    uname = report.os.get("uname")
    if isinstance(uname, str):
        parts = uname.split()
        if len(parts) >= 3 and parts[0] in {"Linux", "Darwin"}:
            identifiers["source_host"] = parts[1]
    redacted = redact_obj(data, include_network_identifiers, identifiers, _report_schema_keys())
    for section, fields in _OWN_WORDS.items():
        for original, item in zip(data[section] or (), redacted[section] or ()):
            for name in fields:
                item[name] = redact_obj(original[name], include_network_identifiers, {})
    for name in {"runtimes", "default_runtime"} & data["docker"].keys():
        redacted["docker"][name] = redact_obj(data["docker"][name], include_network_identifiers, {})
    redacted["anonymized"] = True
    return ScanReport.model_validate(redacted)
