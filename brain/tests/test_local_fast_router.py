"""High-value tests for Smart-UIA dispatch actions and the 0-LLM fast router."""

from __future__ import annotations

import asyncio

import pytest

from freefall.commands import parse_line
from freefall.server.dispatch import (
    SemanticLookup,
    WireSink,
    smart_uia_action_for_element,
)
from freefall.server.local_fast_router import (
    FastRouteMatch,
    click_goal_label,
    try_fast_route,
)


class _FakeClock:
    def now(self) -> float:
        return 1.0


class _NativeActSession:
    def __init__(self, *, ok: bool = True) -> None:
        self.mode = "background"
        self.capabilities = {"ax.act"}
        self.acted: list[tuple] = []
        self.clock = _FakeClock()
        self.calls: list[tuple[str, str]] = []
        self.ok = ok

    async def ax_act(self, el_id: str, action: str = "invoke", value=None):
        self.calls.append((el_id, action))
        return {"ok": self.ok, "error": "" if self.ok else "failed"}


def test_dispatch_native_uia_pattern_action_expands_and_falls_back():
    async def _run() -> None:
        sink = object.__new__(WireSink)
        sink.scripted = False
        session = _NativeActSession()
        sink.s = session
        cmd = parse_line("click ui#e5")
        element = {
            "id": "e5",
            "role": "TreeItem",
            "title": "System",
            "value": "collapsed",
            "patterns": ["expand", "invoke"],
        }
        lookup = SemanticLookup(
            (5, 5),
            element=element,
            uia_action=smart_uia_action_for_element(element),
        )
        result = await sink._try_smart_uia_action(cmd, lookup)
        assert result is not None
        assert result.error is None
        assert result.strategy == "uia"
        assert result.verify_method == "uia_expand"
        assert session.calls == [("e5", "expand")]
        assert len(session.acted) == 1

        # A failed native call returns None so the dispatcher can fall back to a click.
        failing = _NativeActSession(ok=False)
        sink.s = failing
        assert await sink._try_smart_uia_action(cmd, lookup) is None
        assert failing.calls == [("e5", "expand")]
        # Ordinary invokable buttons keep the coordinate-click path.
        button = {"id": "e6", "role": "Button", "title": "Save", "patterns": ["invoke"]}
        assert (
            await sink._try_smart_uia_action(
                parse_line("click ui#e6"),
                SemanticLookup(
                    (6, 6),
                    element=button,
                    uia_action=smart_uia_action_for_element(button),
                ),
            )
            is None
        )

    asyncio.run(_run())


def test_smart_uia_action_for_element_selects_native_patterns():
    assert (
        smart_uia_action_for_element(
            {"role": "TreeItem", "patterns": ["expand", "invoke"], "value": "collapsed"}
        )
        == "expand"
    )
    assert (
        smart_uia_action_for_element(
            {"role": "MenuItem", "patterns": ["expand"], "value": "partially_expanded"}
        )
        == "expand"
    )
    assert (
        smart_uia_action_for_element(
            {"role": "ListItem", "patterns": ["invoke", "select"], "value": ""}
        )
        == "select"
    )
    assert (
        smart_uia_action_for_element(
            {"role": "TabItem", "patterns": ["select"], "value": "unselected"}
        )
        == "select"
    )
    assert (
        smart_uia_action_for_element(
            {"role": "TabItem", "patterns": ["select"], "value": "selected"}
        )
        == "click"
    )
    assert (
        smart_uia_action_for_element(
            {"role": "CheckBox", "patterns": ["toggle", "invoke"], "value": "unchecked"}
        )
        == "toggle"
    )
    assert (
        smart_uia_action_for_element(
            {"role": "Switch", "patterns": ["toggle"], "value": ""}
        )
        == "toggle"
    )
    assert (
        smart_uia_action_for_element(
            {"role": "Button", "patterns": ["invoke"], "value": ""}
        )
        == "invoke"
    )
    assert smart_uia_action_for_element({"role": "Button", "patterns": []}) == "click"


def test_fast_route_scroll_and_safe_shortcuts():
    scroll = try_fast_route("scroll down 600")
    assert isinstance(scroll, FastRouteMatch)
    assert scroll.lines == ["scroll down 600"]
    assert scroll.reason == "scroll"
    assert scroll.confidence >= 0.9

    assert try_fast_route("scroll up 10").lines == ["scroll up 100"]
    assert try_fast_route("scroll down 5000").lines == ["scroll down 2000"]
    assert try_fast_route("scroll down").lines == ["scroll down 400"]
    assert try_fast_route("nach oben scrollen 700").lines == ["scroll up 700"]
    assert try_fast_route("nach unten scrollen").lines == ["scroll down 400"]

    assert try_fast_route("press enter").lines == ["press enter"]
    assert try_fast_route("enter druecken").lines == ["press enter"]
    assert try_fast_route("press escape").lines == ["press escape"]
    assert try_fast_route("escape").lines == ["press escape"]
    assert try_fast_route("new tab").lines == ["press ctrl+t"]
    assert try_fast_route("neuer tab").lines == ["press ctrl+t"]
    settings = try_fast_route("open settings")
    assert settings is not None and settings.lines == ["press win+i"]
    assert try_fast_route("einstellungen oeffnen").lines == ["press win+i"]
    assert try_fast_route("einstellungen öffnen").lines == ["press win+i"]
    assert try_fast_route("focus address bar").lines == ["press ctrl+l"]
    assert try_fast_route("adresszeile").lines == ["press ctrl+l"]


def test_fast_route_exact_unique_uia_click_uses_id_or_title():
    elements = [
        {"id": "e5", "title": "System", "role": "Button"},
        {"id": "e6", "title": "Network & internet", "role": "ListItem"},
    ]
    match = try_fast_route("click System", elements)
    assert match is not None
    assert match.lines == ["click ui#e5"]
    assert match.reason
    assert match.confidence >= 0.9

    # Exact id match works too (case-insensitive).
    assert try_fast_route("click E5", elements).lines == ["click ui#e5"]
    # Without an id, fall back to the exact original title.
    title_only = try_fast_route(
        'click "System"', [{"title": "System", "role": "Button"}]
    )
    assert title_only is not None
    assert title_only.lines == ['click ui:"System"']
    # German verbs and "auf" preposition are supported.
    assert try_fast_route("klicke auf System", elements).lines == ["click ui#e5"]
    assert try_fast_route("öffne System", elements).lines == ["click ui#e5"]


@pytest.mark.parametrize(
    "goal",
    [
        "",
        "   ",
        "scroll down 500 this is a very long goal that exceeds the eighty character fast route safety limit ok",
        "open settings and click power",
        "click System then click Power",
        "click System, click Power",
        "click System; click Power",
        "klicke System und druecke Enter",
        "klicke System dann Enter",
        "click System -> click Power",
    ],
)
def test_fast_route_refuses_multistep_and_oversized_goals(goal: str):
    elements = [{"id": "e5", "title": "System"}, {"id": "e6", "title": "Power"}]
    assert try_fast_route(goal, elements) is None


@pytest.mark.parametrize(
    "goal",
    [
        "click Delete",
        "click Remove",
        "click Erase",
        "click Format",
        "click Reset",
        "click Send",
        "click Submit",
        "click Publish",
        "click Close",
        "click Exit",
        "click Quit",
        "klicke auf Löschen",
        "click loeschen",
        "click entfernen",
        "click senden",
        "click schliessen",
        "click beenden",
        "click System and click Close",
    ],
)
def test_fast_route_never_routes_destructive_intent(goal: str):
    destructive_titles = [
        "Delete",
        "Remove",
        "Erase",
        "Format",
        "Reset",
        "Send",
        "Submit",
        "Publish",
        "Close",
        "Exit",
        "Quit",
        "Löschen",
        "loeschen",
        "entfernen",
        "senden",
        "schliessen",
        "beenden",
    ]
    elements = [{"id": "e5", "title": "System"}] + [
        {"id": f"d{i}", "title": title}
        for i, title in enumerate(destructive_titles, start=10)
    ]
    assert try_fast_route(goal, elements) is None


@pytest.mark.parametrize(
    ("goal", "destructive", "harmless"),
    [
        ("click rows", "Delete rows", "Insert rows"),
        ("open history", "Clear history", "Show history"),
        ("click account", "Delete account", "Account details"),
        ("klicke formular", "Formular absenden", "Formular drucken"),
        # An exact id match carries no hint about what the control does either.
        ("click e5", "Discard draft", "Save draft"),
    ],
)
def test_fast_route_never_reaches_a_destructive_control_from_a_harmless_goal(
    goal: str, destructive: str, harmless: str
):
    def route(title: str, description: str = ""):
        element = {"id": "e5", "role": "Button", "title": title, "description": description}
        return try_fast_route(goal, [element])

    assert route(destructive) is None
    assert route(harmless, description=destructive) is None
    assert route(harmless).lines == ["click ui#e5"]


def test_fast_route_click_fails_closed_on_ambiguity_and_unsafe_elements():
    assert try_fast_route("click Missing", [{"id": "e5", "title": "System"}]) is None
    # Duplicate exact titles are ambiguous -> fail closed.
    assert (
        try_fast_route(
            "click Save",
            [
                {"id": "e1", "title": "Save", "x": 10},
                {"id": "e2", "title": "Save", "x": 200},
            ],
        )
        is None
    )
    # Occluded, disabled, password and destructive-titled elements are skipped.
    assert (
        try_fast_route(
            "click Save",
            [{"id": "e1", "title": "Save", "occluded": True}],
        )
        is None
    )
    assert (
        try_fast_route(
            "click Save",
            [{"id": "e1", "title": "Save", "enabled": False}],
        )
        is None
    )
    assert (
        try_fast_route(
            "click Save",
            [{"id": "e1", "title": "Save", "is_password": True}],
        )
        is None
    )
    assert (
        try_fast_route(
            "klicke auf Minimize",
            [{"id": "e1", "title": "Minimize"}],
        )
        is None
    )
    # One visible unique match wins even if an occluded duplicate exists.
    match = try_fast_route(
        "click Save",
        [
            {"id": "e1", "title": "Save", "occluded": True},
            {"id": "e2", "title": "Save", "occluded": False},
        ],
    )
    assert match is not None and match.lines == ["click ui#e2"]


def test_fast_route_german_natural_language_click_uses_phrase_hint_and_compound_parts():
    goal = "Wähle das Auswahl-Werkzeug (Rechteckauswahl) in Paint"
    assert click_goal_label(goal) is not None

    paint_tree = [
        {
            "id": "e10",
            "title": "Auswahl",
            "description": "Rechteckauswahl",
            "role": "Button",
        },
        {"id": "e11", "title": "Radiergummi", "role": "Button"},
        {"id": "e12", "title": "Auswahl umkehren", "role": "Button"},
    ]
    main_match = try_fast_route(goal, paint_tree)
    assert main_match is not None
    assert main_match.lines == ["click ui#e10"]
    assert main_match.confidence >= 0.9

    # The parenthetical hint resolves when it is the only matching label in the tree.
    hint_match = try_fast_route(
        goal,
        [
            {"id": "e20", "title": "Radiergummi", "role": "Button"},
            {"id": "e21", "title": "Rechteckauswahl", "role": "MenuItem"},
        ],
    )
    assert hint_match is not None
    assert hint_match.lines == ["click ui#e21"]

    # Hyphenated German compounds keep their non-filler parts as candidates.
    compound_match = try_fast_route(
        "Klicke auf das Auswahl-Werkzeug in Paint",
        [{"id": "e30", "title": "Auswahl", "role": "Button"}],
    )
    assert compound_match is not None
    assert compound_match.lines == ["click ui#e30"]

    # English natural-language phrasing strips the verb and filler words too.
    english_match = try_fast_route(
        "Select the Rectangle select tool in Paint",
        [
            {
                "id": "e40",
                "title": "Rectangle select",
                "automation_id": "RectSelect",
                "role": "Button",
            },
            {"id": "e41", "title": "Pencil", "role": "Button"},
        ],
    )
    assert english_match is not None
    assert english_match.lines == ["click ui#e40"]


def test_fast_route_natural_language_matches_description_and_automation_id():
    goal = "Wähle das Auswahl-Werkzeug (Rechteckauswahl) in Paint"
    desc_match = try_fast_route(
        goal,
        [
            {
                "id": "e50",
                "title": "Werkzeug",
                "description": "Rechteckauswahl",
                "role": "Button",
            }
        ],
    )
    assert desc_match is not None
    assert desc_match.lines == ["click ui#e50"]

    id_match = try_fast_route(
        goal,
        [
            {
                "id": "e51",
                "title": "Unnamed tool",
                "automation_id": "Auswahl",
                "role": "Button",
            }
        ],
    )
    assert id_match is not None
    assert id_match.lines == ["click ui#e51"]


def test_fast_route_natural_language_destructive_and_ambiguous_ties_fail_closed():
    goal = "Wähle das Auswahl-Werkzeug (Rechteckauswahl) in Paint"
    assert click_goal_label("Wähle Löschen in Paint") is None
    assert (
        try_fast_route(
            "Wähle Löschen in Paint",
            [
                {"id": "a1", "title": "Auswahl", "role": "Button"},
                {"id": "d1", "title": "Löschen", "role": "Button"},
            ],
        )
        is None
    )
    assert (
        try_fast_route(
            "Select Delete tool in Paint",
            [
                {"id": "d1", "title": "Delete", "role": "Button"},
                {"id": "a1", "title": "Auswahl", "role": "Button"},
            ],
        )
        is None
    )

    # Ambiguous ties still fail closed to the planner/cloud.
    assert (
        try_fast_route(
            goal,
            [
                {"id": "a1", "title": "Auswahl", "role": "Button"},
                {"id": "a2", "title": "Auswahl", "role": "Button"},
            ],
        )
        is None
    )
    assert (
        try_fast_route(
            goal,
            [
                {"id": "a1", "title": "Auswahl", "role": "Button"},
                {"id": "a2", "title": "Rechteckauswahl", "role": "Button"},
            ],
        )
        is None
    )

    # Password, occluded and disabled guards stay in force for natural phrasing.
    assert (
        try_fast_route(
            goal,
            [
                {
                    "id": "p1",
                    "title": "Auswahl",
                    "role": "Button",
                    "is_password": True,
                }
            ],
        )
        is None
    )
    assert (
        try_fast_route(
            goal,
            [
                {
                    "id": "o1",
                    "title": "Auswahl",
                    "role": "Button",
                    "occluded": True,
                }
            ],
        )
        is None
    )
    assert (
        try_fast_route(
            goal,
            [
                {
                    "id": "x1",
                    "title": "Auswahl",
                    "role": "Button",
                    "enabled": False,
                }
            ],
        )
        is None
    )
