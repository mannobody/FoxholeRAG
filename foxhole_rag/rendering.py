"""Render deterministic answers from Wiki vehicle cards."""

import re

from foxhole_rag.routing import VEHICLE_SPEC_REQUEST, VEHICLE_VARIANT_REQUEST
from foxhole_rag.sources import source_title


VEHICLE_SPEC_FIELDS = {
    "vehicle_hp": ("Прочность (HP)", "Health (HP)"),
    "armour_hp": ("Броня (HP)", "Armour (HP)"),
    "crew": ("Экипаж", "Crew"),
    "passengers": ("Пассажиры", "Passengers"),
    "slots": ("Слоты инвентаря", "Inventory slots"),
    "fueltype": ("Тип топлива", "Fuel type"),
    "fuelcap": ("Запас топлива (л)", "Fuel capacity (L)"),
}


def vehicle_specification(vehicle, question):
    normalized = question.casefold().strip()
    if not VEHICLE_SPEC_REQUEST.search(normalized):
        return ""
    if re.search(r"[,;\n]|[?].+|\b(?:и|только|and|only)\b", normalized):
        return ""
    language = 0 if re.search(r"[а-яё]", normalized) else 1
    stats = vehicle.get("vehicle_stats", {})
    details = [
        f"- {labels[language]} — {stats[key]}"
        for key, labels in VEHICLE_SPEC_FIELDS.items()
        if key in stats
    ]
    weapons = vehicle.get("vehicle_armament", [])
    if weapons:
        label = ("Вооружение", "Armament")[language]
        details.append(f"- {label} — {', '.join(weapons)}")
    if not details:
        return ""
    title, url = source_title(vehicle, "")
    heading = ("Источник", "Source")[language]
    return "\n".join([f"**{vehicle['vehicle_name']}** [1]", "", *details, "", f"**{heading}**", f"- [1] [{title}]({url})"])


def vehicle_variant_list(vehicle, question):
    variants = vehicle.get("vehicle_variants")
    if not variants or not VEHICLE_VARIANT_REQUEST.match(question.casefold().strip()):
        return ""
    title, url = source_title(vehicle, "")
    name = vehicle["vehicle_name"]
    if re.search(r"[а-яё]", question.casefold()):
        intro = f"В карточке **{name}** указаны следующие модификации [1]."
        heading = "Источник"
    else:
        intro = f"The **{name}** infobox lists these variants [1]."
        heading = "Source"
    entries = [f"- {variant}" for variant in variants]
    return "\n".join([intro, "", *entries, "", f"**{heading}**", f"- [1] [{title}]({url})"])
