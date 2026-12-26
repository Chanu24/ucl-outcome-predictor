"""Canonical team-name mapping for UCL matches.

openfootball files use varying club names across seasons (e.g. "Inter",
"FC Internazionale Milano"; "Sport Lisboa e Benfica", "SL Benfica",
"Sporting Clube de Portugal"). This module maps every observed spelling to a
single canonical club identifier so that team-strength and form features are
computed per club, not per spelling.

The mapping was built by enumerating all unique team names in the parsed
dataset and grouping spelling variants of the same club. It is intentionally
explicit (not fuzzy) so that genuinely different clubs that share words --
e.g. AC Sparta Praha vs SK Slavia Praha, Maccabi Haifa vs Maccabi Tel Aviv --
are never merged.
"""

from __future__ import annotations

# canonical name -> list of observed aliases (canonical included first)
TEAM_ALIASES: dict[str, list[str]] = {
    "1. FC Union Berlin": ["1. FC Union Berlin"],
    "1899 Hoffenheim": ["1899 Hoffenheim"],
    "AC Milan": ["AC Milan"],
    "AC Sparta Praha": ["AC Sparta Praha"],
    "SK Slavia Praha": ["SK Slavia Praha", "Slavia Praha"],
    "AEK Athens": ["AEK Athen"],
    "AFC Ajax": ["AFC Ajax"],
    "APOEL Nicosia": ["APOEL Nikosia"],
    "AS Monaco": ["AS Monaco", "AS Monaco FC"],
    "AS Roma": ["AS Roma"],
    "Arsenal": ["Arsenal FC"],
    "Aston Villa": ["Aston Villa FC"],
    "Atalanta": ["Atalanta", "Atalanta BC"],
    "Athletic Club": ["Athletic Club"],
    "Atlético Madrid": ["Atlético Madrid", "Club Atlético de Madrid"],
    "Austria Wien": ["Austria Wien"],
    "BATE Borisov": ["BATE Borisov"],
    "BSC Young Boys": ["BSC Young Boys"],
    "Bayer Leverkusen": ["Bayer 04 Leverkusen", "Bayer Leverkusen"],
    "Bayern München": ["Bayern München", "FC Bayern München"],
    "Beşiktaş": ["Beşiktaş"],
    "Bologna": ["Bologna FC 1909"],
    "Borussia Mönchengladbach": ["Bor. Mönchengladbach"],
    "Borussia Dortmund": ["Borussia Dortmund"],
    "CFR Cluj": ["CFR Cluj"],
    "CSKA Moscow": ["CSKA Moskva"],
    "Celtic": ["Celtic FC"],
    "Chelsea": ["Chelsea FC"],
    "Club Brugge": ["Club Brugge KV"],
    "Crvena Zvezda": ["Crvena Zvezda", "FK Crvena Zvezda"],
    "Dinamo Kyiv": ["Dinamo Kiev"],
    "GNK Dinamo Zagreb": ["Dinamo Zagreb", "GNK Dinamo Zagreb"],
    "Eintracht Frankfurt": ["Eintracht Frankfurt"],
    "FC Barcelona": ["FC Barcelona"],
    "FC Basel": ["FC Basel 1893"],
    "FC Copenhagen": ["FC København"],
    "FC Inter Milan": ["FC Internazionale Milano", "Inter"],
    "FC Midtjylland": ["FC Midtjylland"],
    "FC Nordsjælland": ["FC Nordsjælland"],
    "FC Porto": ["FC Porto"],
    "RB Salzburg": ["RB Salzburg", "FC Red Bull Salzburg"],
    "FC Schalke 04": ["FC Schalke 04"],
    "FC Sheriff Tiraspol": ["FC Sheriff"],
    "FC Steaua București": ["FC Steaua Bucureşti"],
    "FK Astana": ["FK Astana"],
    "FK Bodø/Glimt": ["FK Bodø/Glimt"],
    "FK Kairat Almaty": ["FK Kairat"],
    "FK Krasnodar": ["FK Krasnodar"],
    "FK Rostov": ["FK Rostov"],
    "Shakhtar Donetsk": ["FK Shakhtar Donetsk", "Shakhtar Donetsk"],
    "Spartak Moscow": ["Spartak Moskva"],
    "Ferencvárosi TC": ["Ferencvárosi TC"],
    "Feyenoord": ["Feyenoord", "Feyenoord Rotterdam"],
    "Galatasaray": ["Galatasaray", "Galatasaray SK"],
    "Girona": ["Girona FC"],
    "Juventus": ["Juventus", "Juventus FC"],
    "KAA Gent": ["KAA Gent"],
    "KRC Genk": ["KRC Genk"],
    "SS Lazio": ["Lazio Roma", "SS Lazio"],
    "Legia Warszawa": ["Legia Warszawa"],
    "Leicester City": ["Leicester City"],
    "Lille": ["Lille OSC"],
    "Liverpool": ["Liverpool FC"],
    "Lokomotiv Moscow": ["Lokomotiv Moskva"],
    "Maccabi Haifa": ["Maccabi Haifa"],
    "Maccabi Tel Aviv": ["Maccabi Tel Aviv"],
    "Malmö FF": ["Malmö FF"],
    "Manchester City": ["Manchester City", "Manchester City FC"],
    "Manchester United": ["Manchester United", "Manchester United FC"],
    "Montpellier": ["Montpellier HSC"],
    "Málaga": ["Málaga CF"],
    "NK Maribor": ["NK Maribor"],
    "Newcastle United": ["Newcastle United FC"],
    "Olympiacos": ["Olympiakos Piraeus", "PAE Olympiakos SFP"],
    "Olympique Lyonnais": ["Olympique Lyonnais"],
    "Olympique Marseille": ["Olympique Marseille", "Olympique de Marseille"],
    "Oțelul Galați": ["Oţelul Galaţi"],
    "Ludogorets Razgrad": ["PFC Ludogorets Razgrad"],
    "PSV Eindhoven": ["PSV", "PSV Eindhoven"],
    "Paphos": ["Paphos FC"],
    "Paris Saint-Germain": ["Paris Saint-Germain", "Paris Saint-Germain FC"],
    "Qarabağ": ["Qarabağ Ağdam FK", "Qarabağ FK"],
    "RB Leipzig": ["RB Leipzig"],
    "RSC Anderlecht": ["RSC Anderlecht"],
    "RC Lens": ["Racing Club de Lens"],
    "Rangers": ["Rangers FC"],
    "Real Madrid": ["Real Madrid", "Real Madrid CF"],
    "Real Sociedad": ["Real Sociedad", "Real Sociedad de Fútbol"],
    "Royal Antwerp": ["Royal Antwerp FC"],
    "Union Saint-Gilloise": ["Royale Union Saint-Gilloise"],
    "SK Sturm Graz": ["SK Sturm Graz"],
    "SL Benfica": ["SL Benfica", "Sport Lisboa e Benfica"],
    "Sporting Braga": ["Sporting Braga", "Sporting Clube de Braga"],
    "Sporting CP": ["Sporting CP", "Sporting Clube de Portugal"],
    "Stade Brestois 29": ["Stade Brestois 29"],
    "Stade Rennais": ["Stade Rennais"],
    "Tottenham Hotspur": ["Tottenham Hotspur", "Tottenham Hotspur FC"],
    "Trabzonspor": ["Trabzonspor"],
    "Valencia": ["Valencia CF"],
    "VfB Stuttgart": ["VfB Stuttgart"],
    "VfL Wolfsburg": ["VfL Wolfsburg"],
    "Viktoria Plzeň": ["Viktoria Plzeň"],
    "Villarreal": ["Villarreal CF"],
    "Zenit Saint Petersburg": ["Zenit St. Petersburg"],
    "İstanbul Başakşehir": ["İstanbul Başakşehir"],
    "SSC Napoli": ["SSC Napoli"],
    "Sevilla": ["Sevilla FC"],
    "Slovan Bratislava": ["ŠK Slovan Bratislava"],
}

# alias -> canonical lookup
_ALIAS_TO_CANONICAL: dict[str, str] = {
    alias: canonical for canonical, aliases in TEAM_ALIASES.items() for alias in aliases
}


def canonical_team(name: str) -> str:
    """Map an observed team name to its canonical club name.

    Raises KeyError for unmapped names so missing aliases are caught loudly
    during preprocessing rather than silently splitting a club's history.
    """
    return _ALIAS_TO_CANONICAL[name]


def unmapped_teams(names: list[str]) -> list[str]:
    """Return observed names that have no canonical mapping."""
    return sorted({n for n in names if n not in _ALIAS_TO_CANONICAL})


# Spellings that occur only in the domestic files -> canonical name. Names in
# neither table are used as they are.
DOMESTIC_ALIASES: dict[str, str] = {
    # England
    "Brighton & Hove Albion FC": "Brighton & Hove Albion",
    "Crystal Palace FC": "Crystal Palace",
    "Hull City AFC": "Hull City",
    "Leicester City FC": "Leicester City",
    "Norwich City FC": "Norwich City",
    "Sheffield United FC": "Sheffield United",
    "West Bromwich Albion FC": "West Bromwich Albion",
    "West Ham United FC": "West Ham United",
    "Wolverhampton Wanderers FC": "Wolverhampton Wanderers",
    # Germany
    "FC St. Pauli 1910": "FC St. Pauli",
    "SV Werder Bremen": "Werder Bremen",
    "SpVgg Greuther Fürth 1903": "SpVgg Greuther Fürth",
    "TSG 1899 Hoffenheim": "1899 Hoffenheim",
    # Spain
    "Deportivo Alavés": "CD Alavés",
    "RC Celta de Vigo": "RC Celta",
    "RC Deportivo La Coruña": "Deportivo La Coruña",
    "RCD Espanyol de Barcelona": "Espanyol Barcelona",
    "Rayo Vallecano de Madrid": "Rayo Vallecano",
    "Real Betis Balompié": "Real Betis",
    "Real Valladolid CF": "Real Valladolid",
    # Italy
    "Bologna FC": "Bologna",
    "Hellas Verona FC": "Hellas Verona",
    "Parma FC": "Parma Calcio 1913",
    "UC Sampdoria": "Sampdoria",
    "US Sassuolo Calcio": "Sassuolo Calcio",
    # France
    "ES Troyes AC": "ESTAC Troyes",
    "RC Strasbourg Alsace": "RC Strasbourg",
    "Stade Rennais FC 1901": "Stade Rennais",
    # Netherlands
    "AZ": "AZ Alkmaar",
    "FC Twente '65": "FC Twente",
    "NEC": "NEC Nijmegen",
    "SBV Vitesse": "Vitesse",
    "SC Cambuur-Leeuwarden": "SC Cambuur",
    "SC Heerenveen": "sc Heerenveen",
    "Willem II Tilburg": "Willem II",
    # Portugal
    "Boavista FC": "Boavista",
    "GD Estoril Praia": "GD Estoril",
    "Gil Vicente FC": "Gil Vicente",
}


def domestic_club(name: str) -> str:
    """Canonical name for a club in a domestic-league file."""
    return _ALIAS_TO_CANONICAL.get(name) or DOMESTIC_ALIASES.get(name, name)
