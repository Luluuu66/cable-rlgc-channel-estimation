"""Publish the project progress note without fitting models or loading blind data."""
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import quote, urlsplit

NOTE = Path("docs/experiment_log/研究主線與進度.md")
PAGE = "research-progress.html"
START = "<!-- reports:start -->"
END = "<!-- reports:end -->"


def write_changed(path, content):
    if path.exists() and path.read_text(encoding="utf8") == content:
        return
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(path)


def fair_summary(log, status):
    """Use only the published Markdown, never open predictions, labels or caches."""
    if status == "驗證中":
        return "驗證中，尚無盲測排名"
    if status or not log.is_file():
        return status or "已有報告"
    scores = []
    for line in log.read_text(encoding="utf8").splitlines():
        if line.startswith(("|共同 128 維（不含 VMD）|", "|LS-SVM 全輸出（不含 VMD）|")):
            _, rule, model, _, score, *_ = line.split("|")
            scores.append(f"{rule.split('（')[0]} {model} {score} Ω")
    return "盲測 RMSE　" + "、".join(scores) if len(scores) == 2 else "已有報告"


def update_note(note, records, completed=None):
    """Replace the delimited index only. Rebuilding a report is not a new run."""
    source = note.read_text(encoding="utf8")
    if source.count(START) != 1 or source.count(END) != 1:
        raise ValueError(f"Check progress markers in {note}")
    before, rest = source.split(START)
    previous, after = rest.split(END)
    last = next((s for s in previous.splitlines() if s.startswith("最近執行完成")), "")
    if completed:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
        last = f"最近執行完成的步驟為 `{completed}`（{stamp} 台灣時間）。"
    lines = [""]
    if last:
        lines += [last, ""]
    lines += ["| 實驗 | 報告 | 發布進度 |", "|---|---|---|"]
    for stage, number, title, file, status in records:
        if stage == "14_fair_comparison":
            status = fair_summary(note.parent / "fair3600.md", status)
        title = re.sub(r"[\r\n|]+", " ", title).replace("[", "［").replace("]", "］")
        label = f"[{title}](../../reports/html/{quote(file)})" if not status.startswith(("預留", "待產生")) else title
        lines.append(f"| {number} | {label} | {status or '已有報告'} |")
    return source, before + START + "\n".join(lines) + "\n" + END + after


def inline(text):
    """Inline syntax used by the note. The MD and HTML directories are equally deep."""
    def token(match):
        label, href, bold, code = match.groups()
        if href:
            if urlsplit(href).scheme not in ("", "http", "https"):
                return escape(label)
            if href.startswith("../../reports/html/"):
                href = href.removeprefix("../../reports/html/")
            elif not href.startswith(("../", "#", "http:", "https:")):
                href = "../../docs/experiment_log/" + href
            return f'<a href="{escape(href)}">{escape(label)}</a>'
        if bold:
            return f"<strong>{escape(bold)}</strong>"
        return f"<code>{escape(code)}</code>"

    pattern = re.compile(r"\[([^\]]+)\]\(([^)]+)\)|\*\*(.+?)\*\*|`([^`]+)`")
    parts, pos = [], 0
    for match in pattern.finditer(text):
        parts.extend([escape(text[pos:match.start()]), token(match)])
        pos = match.end()
    return "".join(parts) + escape(text[pos:])


def render_table(lines, overview):
    rows = [[v.strip() for v in line.strip("|").split("|")] for line in lines]
    headers, _, *data = rows
    markup = ['<div class="table"><table><thead><tr>']
    markup.extend(f'<th scope="col">{inline(h)}</th>' for h in headers)
    markup.append("</tr></thead><tbody>")
    for n, row in enumerate(data):
        if len(row) != len(headers):
            raise ValueError(f"Unexpected research table row: {row}")
        markup.append("<tr>")
        for i, cell in enumerate(row):
            value = inline(cell)
            if overview and i == 0:
                value = f'<a href="#part-{n+2}">{value}</a>'
            tag = "td" if i else "th"
            attr = f'data-label="{escape(headers[i])}"' if i else 'scope="row"'
            markup.append(f"<{tag} {attr}>{value}</{tag}>")
        markup.append("</tr>")
    return "".join(markup) + "</tbody></table></div>"


def render(source, template):
    """Small offline renderer for the headings, tables, lists and citations in this note."""
    # The HTML header already has the return link.
    lines = source.replace("[實驗報告首頁](../../reports/html/index.html) · ", "").splitlines()
    title = lines.pop(0).removeprefix("# ")
    project, _, page_title = title.rpartition("｜")
    nav, body, intro = [], [], []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line in (START, END):
            continue
        heading = re.match(r"(#{2,3}) (.+)", line)
        if heading:
            depth, label = len(heading[1]), escape(heading[2])
            key = f"part-{len(nav)+1}"
            nav.append(f'<a class="level-{depth}" href="#{key}">{label}</a>')
            if body:
                body.append("</section>")
            body.append(f'<section id="{key}"><h{depth}>{label}</h{depth}>')
        elif line.startswith("|"):
            start = i-1
            while i < len(lines) and lines[i].startswith("|"):
                i += 1
            body.append(render_table(lines[start:i], len(nav) == 1))
        elif re.match(r"(?:-|\d+\.) ", line):
            tag = "ul" if line.startswith("-") else "ol"
            prefix = r"- " if tag == "ul" else r"\d+\. "
            body.append(f"<{tag}>")
            i -= 1
            while i < len(lines) and re.match(prefix, lines[i]):
                item = re.sub(prefix, "", lines[i], count=1)
                task = re.match(r"\[([ xX])\] ", item)
                if task:
                    state = "待辦" if task[1] == " " else "完成"
                    body.append(f'<li class="task"><b>{state}</b>{inline(item[4:])}</li>')
                else:
                    body.append(f"<li>{inline(item)}</li>")
                i += 1
            body.append(f"</{tag}>")
        elif line.startswith("> "):
            body.append(f"<blockquote>{inline(line[2:])}</blockquote>")
        else:
            (body if nav else intro).append(f"<p>{inline(line)}</p>")
    return (template.replace("<!--title-->", escape(title))
            .replace("<!--project-->", escape(project)).replace("<!--heading-->", escape(page_title))
            .replace("<!--intro-->", "".join(intro)).replace("<!--nav-->", "".join(nav))
            .replace("<!--body-->", "\n".join(body) + "</section>"))


def sync(root, html, records, completed=None):
    note = root / NOTE
    old, new = update_note(note, records, completed)
    page = render(new, (root/"scripts/research_progress.html").read_text(encoding="utf8"))
    if note.read_text(encoding="utf8") != old:
        raise RuntimeError("研究進度正由其他工作更新，請重新發布。")
    write_changed(note, new)
    write_changed(html/PAGE, page)
