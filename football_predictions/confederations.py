"""National-team -> FIFA confederation map, keyed on martj42 dataset naming.

Only FIFA members (plus a few historical/associate sides that appear in
qualifying or major tournaments) are mapped. Every other entry in the dataset
-- CONIFA sides, regional and sub-national teams (e.g. Catalonia, Yorkshire) --
falls back to "other", a harmless neutral category for the World Cup task.
"""
from __future__ import annotations

UEFA = {
    "Albania", "Andorra", "Armenia", "Austria", "Azerbaijan", "Belarus",
    "Belgium", "Bosnia and Herzegovina", "Bulgaria", "Croatia", "Cyprus",
    "Czech Republic", "Denmark", "England", "Estonia", "Faroe Islands",
    "Finland", "France", "Georgia", "Germany", "Gibraltar", "Greece",
    "Hungary", "Iceland", "Israel", "Italy", "Kazakhstan", "Kosovo", "Latvia",
    "Liechtenstein", "Lithuania", "Luxembourg", "Malta", "Moldova",
    "Montenegro", "Netherlands", "North Macedonia", "Northern Ireland",
    "Norway", "Poland", "Portugal", "Republic of Ireland", "Romania", "Russia",
    "San Marino", "Scotland", "Serbia", "Slovakia", "Slovenia", "Spain",
    "Sweden", "Switzerland", "Turkey", "Ukraine", "Wales",
    "Yugoslavia", "Czechoslovakia", "German DR",
}

CONMEBOL = {
    "Argentina", "Bolivia", "Brazil", "Chile", "Colombia", "Ecuador",
    "Paraguay", "Peru", "Uruguay", "Venezuela",
}

CONCACAF = {
    "Anguilla", "Antigua and Barbuda", "Aruba", "Bahamas", "Barbados",
    "Belize", "Bermuda", "Bonaire", "British Virgin Islands", "Canada",
    "Cayman Islands", "Costa Rica", "Cuba", "Cura\u00e7ao", "Dominica",
    "Dominican Republic", "El Salvador", "French Guiana", "Grenada",
    "Guadeloupe", "Guatemala", "Guyana", "Haiti", "Honduras", "Jamaica",
    "Martinique", "Mexico", "Montserrat", "Nicaragua", "Panama",
    "Puerto Rico", "Saint Barth\u00e9lemy", "Saint Kitts and Nevis",
    "Saint Lucia", "Saint Martin", "Saint Vincent and the Grenadines",
    "Sint Maarten", "Suriname", "Trinidad and Tobago",
    "Turks and Caicos Islands", "United States",
    "United States Virgin Islands",
}

CAF = {
    "Algeria", "Angola", "Benin", "Botswana", "Burkina Faso", "Burundi",
    "Cameroon", "Cape Verde", "Central African Republic", "Chad", "Comoros",
    "Congo", "DR Congo", "Djibouti", "Egypt", "Equatorial Guinea", "Eritrea",
    "Eswatini", "Ethiopia", "Gabon", "Gambia", "Ghana", "Guinea",
    "Guinea-Bissau", "Ivory Coast", "Kenya", "Lesotho", "Liberia", "Libya",
    "Madagascar", "Malawi", "Mali", "Mauritania", "Mauritius", "Morocco",
    "Mozambique", "Namibia", "Niger", "Nigeria", "Rwanda",
    "S\u00e3o Tom\u00e9 and Pr\u00edncipe", "Senegal", "Seychelles",
    "Sierra Leone", "Somalia", "South Africa", "South Sudan", "Sudan",
    "Tanzania", "Togo", "Tunisia", "Uganda", "Zambia", "Zimbabwe", "Zanzibar",
}

AFC = {
    "Afghanistan", "Australia", "Bahrain", "Bangladesh", "Bhutan", "Brunei",
    "Cambodia", "China", "Taiwan", "Guam", "Hong Kong", "India", "Indonesia",
    "Iran", "Iraq", "Japan", "Jordan", "Kuwait", "Kyrgyzstan", "Laos",
    "Lebanon", "Macau", "Malaysia", "Maldives", "Mongolia", "Myanmar",
    "Nepal", "North Korea", "Oman", "Pakistan", "Palestine", "Philippines",
    "Qatar", "Saudi Arabia", "Singapore", "South Korea", "Sri Lanka", "Syria",
    "Tajikistan", "Thailand", "Timor-Leste", "Turkmenistan",
    "United Arab Emirates", "Uzbekistan", "Vietnam", "Yemen", "North Vietnam",
    "Vietnam Republic", "South Yemen", "Yemen DPR", "Manchukuo",
}

OFC = {
    "American Samoa", "Cook Islands", "Fiji", "Kiribati", "New Caledonia",
    "New Zealand", "Papua New Guinea", "Samoa", "Solomon Islands", "Tahiti",
    "Tonga", "Tuvalu", "Vanuatu", "Micronesia", "Niue", "Palau",
}

_SETS = {
    "UEFA": UEFA,
    "CONMEBOL": CONMEBOL,
    "CONCACAF": CONCACAF,
    "CAF": CAF,
    "AFC": AFC,
    "OFC": OFC,
}

CONFED_CODES = {
    "other": 0, "UEFA": 1, "CONMEBOL": 2, "CONCACAF": 3, "CAF": 4, "AFC": 5,
    "OFC": 6,
}

_TEAM_TO_CONFED = {
    team: name for name, members in _SETS.items() for team in members
}


def confederation(team: str) -> str:
    """Return the confederation name for a team, or 'other' if unmapped."""
    return _TEAM_TO_CONFED.get(team, "other")


def confederation_code(team: str) -> int:
    """Return the integer confederation code (0 = other) for a team."""
    return CONFED_CODES[confederation(team)]
