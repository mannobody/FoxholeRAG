"""Extract RAG sections from MediaWiki's server-rendered HTML."""

from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
import re


VOID = set("area base br col embed hr img input link meta param source track wbr".split())
HEADINGS = {f"h{level}": level for level in range(1, 7)}
BLOCKS = {"p", "li", "dt", "dd", "figcaption", "pre", "blockquote"}
CONTAINERS = set("root article aside div dl figure footer header main ol section ul".split())
SKIP_CLASSES = {
    "mw-editsection", "mw-jump-link", "toc", "mw-toc", "navbox", "ranger-navbox",
    "tabber__header", "tabber__tabs", "noprint", "reference", "mw-references-wrap",
}


@dataclass
class Element:
    tag: str
    attrs: dict = field(default_factory=dict)
    children: list = field(default_factory=list)

    @property
    def classes(self):
        return set(self.attrs.get("class", "").split())

    def descendants(self):
        for child in self.children:
            if isinstance(child, Element):
                yield child
                yield from child.descendants()


class HTMLTree(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.root = Element("root")
        self.stack = [self.root]
        self.feed(source)
        self.close()

    def handle_starttag(self, tag, attrs):
        node = Element(tag, {key: value or "" for key, value in attrs})
        self.stack[-1].children.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.stack.pop()

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def skip(node):
    return node.tag in {"script", "style", "button", "noscript", "nav", "input"} or bool(node.classes & SKIP_CLASSES)


def inline(node):
    if isinstance(node, str):
        return node
    if skip(node):
        return ""
    if node.tag == "br":
        return " / "
    if node.tag == "img":
        return node.attrs.get("alt", "")
    return "".join(inline(child) for child in node.children)


def clean(text):
    return " ".join(text.split())


def table_rows(table):
    """Keep column labels and merged cell values with each data row."""
    headers = {}
    pending = {}
    caption = next((clean(inline(x)) for x in table.children
                    if isinstance(x, Element) and x.tag == "caption"), "")

    def rows(node):
        for child in node.children:
            if not isinstance(child, Element):
                continue
            if child.tag == "tr":
                yield child
            elif child.tag in {"tbody", "thead", "tfoot"}:
                yield from rows(child)

    def span(cell, key):
        value = cell.attrs.get(key, "")
        return min(100, max(1, int(value))) if value.isdecimal() and len(value) < 4 else 1

    for row_number, row in enumerate(rows(table)):
        cells = [x for x in row.children if isinstance(x, Element) and x.tag in {"td", "th"}]
        if not cells:
            continue
        full_header = all(cell.tag == "th" for cell in cells)
        values = {column: value for column, (until, value) in pending.items() if until > row_number}
        column = 0
        for cell in cells:
            while column in values:
                column += 1
            value = clean(inline(cell))
            for position in range(column, column + span(cell, "colspan")):
                values[position] = value
                if span(cell, "rowspan") > 1:
                    pending[position] = (row_number + span(cell, "rowspan"), value)
                if full_header and value:
                    headers.setdefault(position, [])
                    if value not in headers[position]:
                        headers[position].append(value)
            column += span(cell, "colspan")
        if full_header:
            continue
        fields = []
        for position, value in sorted(values.items()):
            label = " / ".join(headers.get(position, ()))
            field = f"{label}: {value}" if label else value
            if value and field not in fields:
                fields.append(field)
        if fields:
            yield " | ".join(([caption] if caption else []) + fields)


def html_sections(source, load_tab, ancestry=()):
    """Yield (section path, paragraphs), including nested and hidden tab panels."""
    root = HTMLTree(source).root
    labels = {
        unescape(node.attrs["id"]): clean(inline(node))
        for node in root.descendants()
        if node.attrs.get("role") == "tab" and "id" in node.attrs
    }

    def is_panel(node):
        return node.attrs.get("role") == "tabpanel" or "tabber__panel" in node.classes

    def panel_children(node):
        for child in node.children:
            if isinstance(child, Element) and "tabber__section" in child.classes:
                yield from panel_children(child)
            else:
                yield child

    def panels(node):
        panel = None
        for child in panel_children(node):
            if isinstance(child, Element) and is_panel(child):
                if panel is not None:
                    yield panel
                panel = Element(child.tag, child.attrs, list(child.children))
            elif panel is not None:
                # A closing tag inside transcluded HTML can end the tab panel
                # early. Keep its remaining content with the preceding panel.
                panel.children.append(child)
        if panel is not None:
            yield panel

    def flow(children):
        parts = []
        for child in children:
            if isinstance(child, str):
                parts.append(child)
            elif skip(child):
                continue
            elif (child.tag in HEADINGS or child.tag in BLOCKS or child.tag in CONTAINERS
                  or child.tag in {"table", "hr"} or child.attrs.get("role") == "tabpanel"):
                if text := clean("".join(parts)):
                    yield "text", text
                parts.clear()
                yield from blocks(child)
            else:
                parts.append(inline(child))
        if text := clean("".join(parts)):
            yield "text", text

    def blocks(node):
        if skip(node):
            return
        if node.tag in HEADINGS:
            yield "heading", (HEADINGS[node.tag], clean(inline(node)))
        elif "tabber" in node.classes:
            for panel in panels(node):
                yield from blocks(panel)
        elif is_panel(node):
            label_id = unescape(node.attrs.get("aria-labelledby", ""))
            label = labels.get(label_id) or node.attrs.get("data-title") or node.attrs.get("title")
            yield "panel", (label or node.attrs.get("id", "Tab"), node)
        elif title := node.attrs.get("data-mw-tabber-page"):
            revision = node.attrs.get("data-mw-tabber-revision", "")
            if title in ancestry:
                raise ValueError(f"Цикл вкладок TabberNeue: {ancestry + (title,)}")
            fragment = load_tab(title, revision)
            yield "fragment", html_sections(fragment, load_tab, ancestry + (title,))
        elif node.tag == "table":
            yield from (("text", row) for row in table_rows(node))
        elif "pi-data" in node.classes:
            parts = [clean(inline(child)) for child in node.children if isinstance(child, Element)]
            if text := ": ".join(part for part in parts if part):
                yield "text", text
        else:
            yield from flow(node.children)

    def sections(children, prefix):
        headings = []
        paragraphs = []
        for kind, value in children:
            path = prefix + tuple(label for _, label in headings)
            if kind == "text":
                paragraphs.append(value)
                continue
            if paragraphs:
                yield path, paragraphs
                paragraphs = []
            if kind == "heading":
                level, label = value
                if label:
                    while headings and headings[-1][0] >= level:
                        headings.pop()
                    if not path or path[-1].casefold() != label.casefold() or headings:
                        headings.append((level, label))
            elif kind == "panel":
                label, node = value
                yield from sections(flow(node.children), path + (label,))
            else:
                for suffix, body in value:
                    yield path + suffix, body
        if paragraphs:
            yield prefix + tuple(label for _, label in headings), paragraphs

    yield from sections(blocks(root), ())
