#!/usr/bin/env python3
"""Build the `bikeshare_toy` demo database for the ABISS live demo (ICDE 2027).

A small regional bike-sharing company operating in four Sicilian cities.
Everything is deterministic (fixed seed, no clock reads), so rerunning the
script rebuilds the same database and exports.

Run (the xlsx export needs openpyxl, everything else is standard library):

    uv run --no-project --with openpyxl python toy_db/make_toy_db.py

Outputs, relative to this file:
    bikeshare_toy/bikeshare_toy.sqlite
    bikeshare_toy/database_description/<table>.csv   (BIRD format)
    exports/bikeshare_toy.sql
    exports/bikeshare_toy_csv.zip
    exports/bikeshare_toy.xlsx
    exports/bikeshare_toy.zip
"""

import csv
import io
import math
import random
import re
import shutil
import sqlite3
import sys
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

SEED = 2027
DB_ID = "bikeshare_toy"
HERE = Path(__file__).resolve().parent
DB_DIR = HERE / DB_ID
DB_PATH = DB_DIR / f"{DB_ID}.sqlite"
DESC_DIR = DB_DIR / "database_description"
EXPORT_DIR = HERE / "exports"
FIXED_ZIP_TIME = (2025, 12, 31, 12, 0, 0)

# --------------------------------------------------------------------------
# Schema (parent tables first, so the SQL dump loads in order)
# --------------------------------------------------------------------------

SCHEMA = [
    """CREATE TABLE stations (
    station_id   INTEGER PRIMARY KEY,
    name         TEXT    NOT NULL,
    city         TEXT    NOT NULL,
    address      TEXT    NOT NULL,
    latitude     REAL    NOT NULL,
    longitude    REAL    NOT NULL,
    capacity     INTEGER NOT NULL,
    opened_date  TEXT    NOT NULL,
    status       TEXT    NOT NULL
)""",
    """CREATE TABLE members (
    member_id       INTEGER PRIMARY KEY,
    first_name      TEXT    NOT NULL,
    last_name       TEXT    NOT NULL,
    birth_year      INTEGER NOT NULL,
    city            TEXT    NOT NULL,
    plan            TEXT    NOT NULL,
    membership_fee  REAL    NOT NULL,
    join_date       TEXT    NOT NULL,
    status          TEXT    NOT NULL
)""",
    """CREATE TABLE bikes (
    bike_id           INTEGER PRIMARY KEY,
    serial_code       TEXT    NOT NULL UNIQUE,
    bike_type         TEXT    NOT NULL,
    model             TEXT    NOT NULL,
    battery_capacity  INTEGER,
    home_station_id   INTEGER NOT NULL,
    purchase_date     TEXT    NOT NULL,
    price             REAL    NOT NULL,
    status            TEXT    NOT NULL,
    FOREIGN KEY (home_station_id) REFERENCES stations(station_id)
)""",
    """CREATE TABLE trips (
    trip_id           INTEGER PRIMARY KEY,
    bike_id           INTEGER NOT NULL,
    member_id         INTEGER NOT NULL,
    start_station_id  INTEGER NOT NULL,
    end_station_id    INTEGER NOT NULL,
    start_time        TEXT    NOT NULL,
    end_time          TEXT    NOT NULL,
    duration_min      INTEGER NOT NULL,
    distance_km       REAL    NOT NULL,
    fee               REAL    NOT NULL,
    FOREIGN KEY (bike_id)          REFERENCES bikes(bike_id),
    FOREIGN KEY (member_id)        REFERENCES members(member_id),
    FOREIGN KEY (start_station_id) REFERENCES stations(station_id),
    FOREIGN KEY (end_station_id)   REFERENCES stations(station_id)
)""",
    """CREATE TABLE maintenance (
    maintenance_id  INTEGER PRIMARY KEY,
    bike_id         INTEGER NOT NULL,
    station_id      INTEGER NOT NULL,
    reported_date   TEXT    NOT NULL,
    completed_date  TEXT,
    issue_type      TEXT    NOT NULL,
    description     TEXT    NOT NULL,
    cost            REAL,
    status          TEXT    NOT NULL,
    FOREIGN KEY (bike_id)    REFERENCES bikes(bike_id),
    FOREIGN KEY (station_id) REFERENCES stations(station_id)
)""",
]
TABLES = ["stations", "members", "bikes", "trips", "maintenance"]

# --------------------------------------------------------------------------
# Column descriptions (BIRD database_description format)
# (original_column_name, column_name, column_description, data_format, value_description)
# --------------------------------------------------------------------------

DESCRIPTIONS = {
    "stations": [
        ("station_id", "station id", "unique identifier of the docking station", "integer", ""),
        ("name", "station name", "public name of the station shown in the app", "text",
         "names are not unique across cities (e.g. 'Piazza Duomo' exists in Catania and Messina)"),
        ("city", "city", "city where the station is located", "text", "Palermo, Catania, Messina, Siracusa"),
        ("address", "address", "street address of the station", "text", ""),
        ("latitude", "latitude", "latitude of the station (WGS84)", "real", "decimal degrees"),
        ("longitude", "longitude", "longitude of the station (WGS84)", "real", "decimal degrees"),
        ("capacity", "capacity", "number of docks at the station, i.e. how many bikes it can hold", "integer",
         "not related to the battery capacity of e-bikes"),
        ("opened_date", "opened date", "date the station opened to the public", "date", "format: YYYY-MM-DD"),
        ("status", "status", "current operational status of the station", "text",
         "active; maintenance = temporarily out of service; closed = permanently closed"),
    ],
    "members": [
        ("member_id", "member id", "unique identifier of the member", "integer", ""),
        ("first_name", "first name", "first name of the member", "text", ""),
        ("last_name", "last name", "last name of the member", "text", ""),
        ("birth_year", "birth year", "year of birth of the member", "integer", "only the year is stored"),
        ("city", "city", "city of residence of the member", "text",
         "may differ from the city of the stations the member rides from"),
        ("plan", "plan", "subscription plan of the member", "text", "pay_per_ride, monthly, annual"),
        ("membership_fee", "membership fee", "price of the subscription plan paid by the member, in EUR", "real",
         "per month for monthly, per year for annual, 0 for pay_per_ride; reduced for members under 26"),
        ("join_date", "join date", "date the member registered", "date", "format: YYYY-MM-DD"),
        ("status", "status", "current account status", "text", "active, suspended, cancelled"),
    ],
    "bikes": [
        ("bike_id", "bike id", "unique identifier of the bike", "integer", ""),
        ("serial_code", "serial code", "serial code painted on the frame", "text", "format: BK-NNNN"),
        ("bike_type", "bike type", "type of bike", "text", "classic (muscle) or electric (e-bike)"),
        ("model", "model", "commercial model name", "text", ""),
        ("battery_capacity", "battery capacity", "capacity of the e-bike battery in watt-hours", "integer",
         "NULL for classic bikes; not related to the station capacity"),
        ("home_station_id", "home station id", "station the bike is assigned to for rebalancing", "integer",
         "bikes can be picked up and dropped off at any station of the city"),
        ("purchase_date", "purchase date", "date the company bought the bike", "date", "format: YYYY-MM-DD"),
        ("price", "price", "purchase price of the bike paid by the company, in EUR", "real", ""),
        ("status", "status", "current status of the bike", "text",
         "available, in_use, maintenance, retired"),
    ],
    "trips": [
        ("trip_id", "trip id", "unique identifier of the trip", "integer", ""),
        ("bike_id", "bike id", "bike used for the trip", "integer", ""),
        ("member_id", "member id", "member who made the trip", "integer", ""),
        ("start_station_id", "start station id", "station where the trip started (bike unlocked)", "integer", ""),
        ("end_station_id", "end station id", "station where the trip ended (bike docked)", "integer",
         "equal to start_station_id for round trips"),
        ("start_time", "start time", "date and time the bike was unlocked", "datetime",
         "format: YYYY-MM-DD HH:MM:SS, local time"),
        ("end_time", "end time", "date and time the bike was docked", "datetime",
         "format: YYYY-MM-DD HH:MM:SS, local time"),
        ("duration_min", "duration", "trip duration in minutes, stops included", "integer", ""),
        ("distance_km", "distance", "distance ridden in kilometres, from the bike GPS", "real", ""),
        ("fee", "trip fee", "amount charged to the member for this trip, in EUR", "real",
         "pay_per_ride: unlock 1.00 + per minute; monthly/annual: first 30 min included, then 0.50 per extra 30 min; e-bikes cost more"),
    ],
    "maintenance": [
        ("maintenance_id", "maintenance id", "unique identifier of the maintenance intervention", "integer", ""),
        ("bike_id", "bike id", "bike that was repaired", "integer", ""),
        ("station_id", "station id", "station where the bike was picked up for repair", "integer", ""),
        ("reported_date", "reported date", "date the problem was reported", "date", "format: YYYY-MM-DD"),
        ("completed_date", "completed date", "date the repair was completed", "date",
         "format: YYYY-MM-DD; NULL while the intervention is not closed"),
        ("issue_type", "issue type", "category of the problem", "text",
         "flat_tire, brakes, chain, lights, battery, frame"),
        ("description", "description", "short free-text note by the workshop", "text", ""),
        ("cost", "cost", "cost of the repair (parts and labour) in EUR", "real", "NULL while not closed"),
        ("status", "status", "status of the intervention", "text", "open, in_progress, closed"),
    ],
}

# --------------------------------------------------------------------------
# Reference data
# --------------------------------------------------------------------------

# (name, city, address, lat, lon, opened_date)
STATIONS = [
    ("Politeama", "Palermo", "Piazza Ruggero Settimo 1", 38.1245, 13.3557, "2025-01-10"),
    ("Teatro Massimo", "Palermo", "Piazza Giuseppe Verdi 2", 38.1203, 13.3570, "2025-01-10"),
    ("Quattro Canti", "Palermo", "Via Maqueda 180", 38.1157, 13.3616, "2025-01-10"),
    ("Stazione Centrale", "Palermo", "Piazza Giulio Cesare 5", 38.1094, 13.3664, "2025-01-10"),
    ("Foro Italico", "Palermo", "Via Foro Umberto I 20", 38.1170, 13.3720, "2025-01-20"),
    ("La Cala", "Palermo", "Via Cala 14", 38.1190, 13.3680, "2025-01-20"),
    ("Libertà", "Palermo", "Via della Libertà 60", 38.1310, 13.3500, "2025-01-20"),
    ("Giardino Inglese", "Palermo", "Via della Libertà 130", 38.1340, 13.3480, "2025-02-01"),
    ("Università", "Palermo", "Viale delle Scienze 9", 38.1040, 13.3480, "2025-02-01"),
    ("Mondello", "Palermo", "Viale Regina Elena 41", 38.1960, 13.3290, "2025-05-15"),
    ("Notarbartolo", "Palermo", "Via Emanuele Notarbartolo 30", 38.1330, 13.3420, "2025-02-15"),
    ("Zisa", "Palermo", "Piazza Zisa 3", 38.1170, 13.3430, "2025-02-15"),
    ("Piazza Duomo", "Catania", "Piazza del Duomo 1", 37.5025, 15.0874, "2025-01-15"),
    ("Stesicoro", "Catania", "Piazza Stesicoro 10", 37.5077, 15.0861, "2025-01-15"),
    ("Villa Bellini", "Catania", "Via Etnea 300", 37.5110, 15.0850, "2025-01-15"),
    ("Stazione Catania", "Catania", "Piazza Papa Giovanni XXIII 1", 37.5065, 15.0990, "2025-01-15"),
    ("Piazza Europa", "Catania", "Viale Ruggero di Lauria 2", 37.5180, 15.1040, "2025-02-01"),
    ("Cittadella", "Catania", "Via Santa Sofia 64", 37.5270, 15.0730, "2025-02-01"),
    ("Corso Italia", "Catania", "Corso Italia 120", 37.5150, 15.0980, "2025-02-01"),
    ("Teatro Bellini", "Catania", "Piazza Vincenzo Bellini 4", 37.5035, 15.0920, "2025-02-10"),
    ("Piazza Cavour", "Catania", "Piazza Cavour 7", 37.5190, 15.0830, "2025-02-10"),
    ("Piazza Cairoli", "Messina", "Piazza Cairoli 1", 38.1900, 15.5530, "2025-02-01"),
    ("Stazione Marittima", "Messina", "Via Vittorio Emanuele II 12", 38.1880, 15.5610, "2025-02-01"),
    ("Piazza Duomo", "Messina", "Piazza del Duomo 5", 38.1925, 15.5545, "2025-02-01"),
    ("Annunziata", "Messina", "Viale Annunziata 50", 38.2150, 15.5600, "2025-03-01"),
    ("Torre Faro", "Messina", "Via Lanterna 3", 38.2650, 15.6430, "2025-06-01"),
    ("Ortigia", "Siracusa", "Largo XXV Luglio 1", 37.0640, 15.2930, "2025-03-01"),
    ("Fonte Aretusa", "Siracusa", "Lungomare Alfeo 2", 37.0590, 15.2920, "2025-03-01"),
    ("Stazione Siracusa", "Siracusa", "Via Francesco Crispi 1", 37.0700, 15.2800, "2025-03-01"),
    ("Neapolis", "Siracusa", "Viale Paradiso 14", 37.0760, 15.2740, "2025-03-15"),
]
# relative popularity used when drawing trip endpoints (creates "busy" stations)
POPULARITY = [9, 7, 8, 8, 5, 4, 5, 3, 6, 4, 2, 2,
              8, 6, 5, 6, 3, 4, 2, 5, 2,
              6, 4, 5, 2, 2,
              6, 3, 3, 2]
STATION_STATUS = {12: "closed", 19: "maintenance", 26: "maintenance"}  # 1-based ids

FIRST_NAMES = ["Giuseppe", "Salvatore", "Francesco", "Antonino", "Giovanni", "Marco", "Luca",
               "Andrea", "Davide", "Alessandro", "Vincenzo", "Mario", "Paolo", "Rosario", "Gaetano",
               "Maria", "Giulia", "Francesca", "Chiara", "Martina", "Sara", "Federica", "Valentina",
               "Alessia", "Giorgia", "Elisa", "Roberta", "Ilaria", "Rosalia", "Agata", "Carmela"]
LAST_NAMES = ["Russo", "Lombardo", "Messina", "Greco", "Bruno", "La Rosa", "Rizzo", "Marino",
              "Costa", "Caruso", "Puglisi", "Catalano", "Ferrara", "Vitale", "Leone", "Amato",
              "Parisi", "Romano", "Di Stefano", "Sorrentino", "Gallo", "Mancuso", "Spinella",
              "Cusumano", "Lo Cascio", "Scuderi", "Pappalardo", "Calabrese", "Barbera", "Grasso"]

CLASSIC_MODELS = [("Urbano 3V", 480.0), ("Urbano 7V", 590.0)]
ELECTRIC_MODELS = [("E-City 400", 400, 1450.0), ("E-City 500", 500, 1790.0), ("E-Trek 625", 625, 2390.0)]

ISSUES = {
    "flat_tire": (["front tyre punctured", "rear tyre punctured", "slow leak, inner tube replaced"], 8, 25),
    "brakes": (["rear brake pads worn", "front brake cable replaced", "brakes squeaking, adjusted"], 15, 45),
    "chain": (["chain slipping", "chain replaced", "derailleur realigned"], 10, 40),
    "lights": (["rear light not working", "front LED replaced", "dynamo wiring fixed"], 6, 20),
    "battery": (["battery not charging", "battery cell fault, module replaced", "charge port damaged"], 60, 180),
    "frame": (["bent fork after crash", "basket broken", "kickstand replaced"], 20, 120),
}


def iso(d):
    return d.isoformat()


def haversine_km(a, b):
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def rand_date(rng, lo, hi):
    return lo + timedelta(days=rng.randint(0, (hi - lo).days))


# --------------------------------------------------------------------------
# Data generation
# --------------------------------------------------------------------------

def generate(rng):
    # stations ------------------------------------------------------------
    stations = []
    for i, (name, city, addr, lat, lon, opened) in enumerate(STATIONS, start=1):
        capacity = rng.choice([10, 12, 15, 15, 18, 20, 20, 24, 30])
        stations.append((i, name, city, addr, lat, lon, capacity, opened, STATION_STATUS.get(i, "active")))
    by_city = {}
    for s in stations:
        by_city.setdefault(s[2], []).append(s)
    cities = list(by_city)  # insertion order: Palermo, Catania, Messina, Siracusa

    # members -------------------------------------------------------------
    members = []
    city_weights = [len(by_city[c]) for c in cities]
    for i in range(1, 81):
        birth_year = rng.randint(1958, 2006)
        city = rng.choices(cities, weights=city_weights)[0]
        plan = rng.choices(["pay_per_ride", "monthly", "annual"], weights=[35, 35, 30])[0]
        young = 2025 - birth_year < 26
        fee = {"pay_per_ride": 0.0, "monthly": 6.9 if young else 9.9, "annual": 49.0 if young else 79.0}[plan]
        join = rand_date(rng, date(2025, 1, 15), date(2025, 9, 30))
        status = rng.choices(["active", "suspended", "cancelled"], weights=[85, 6, 9])[0]
        members.append((i, rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES), birth_year, city, plan,
                        fee, iso(join), status))

    # bikes ---------------------------------------------------------------
    bikes = []
    statuses = ["available"] * 47 + ["in_use"] * 5 + ["maintenance"] * 5 + ["retired"] * 3
    rng.shuffle(statuses)
    for i in range(1, 61):
        home = rng.choices(stations, weights=POPULARITY)[0]
        if home[8] == "closed":  # do not assign bikes to the closed station
            home = by_city[home[2]][0]
        electric = rng.random() < 0.4
        if electric:
            model, battery, price = rng.choice(ELECTRIC_MODELS)
            btype = "electric"
        else:
            (model, price), battery, btype = rng.choice(CLASSIC_MODELS), None, "classic"
        price = round(price * rng.uniform(0.95, 1.05), 2)
        opened = date.fromisoformat(home[7])
        purchase = rand_date(rng, max(opened - timedelta(days=10), date(2025, 1, 2)), opened)
        bikes.append((i, f"BK-{1000 + i:04d}", btype, model, battery, home[0], iso(purchase), price, statuses[i - 1]))
    bikes_by_city = {c: [b for b in bikes if stations[b[5] - 1][2] == c] for c in cities}

    # trips ---------------------------------------------------------------
    trips = []
    member_activity = [rng.choice([1, 1, 2, 3, 6]) for _ in members]  # a few heavy users
    season_lo, season_hi = date(2025, 3, 1), date(2025, 10, 31)
    while len(trips) < 300:
        m = rng.choices(members, weights=member_activity)[0]
        # 10% of the trips happen in another city (members travel)
        city = m[4] if rng.random() < 0.9 else rng.choice(cities)
        day = rand_date(rng, max(date.fromisoformat(m[7]), season_lo), season_hi) \
            if date.fromisoformat(m[7]) <= season_hi else None
        if day is None:
            continue
        open_st = [s for s in by_city[city] if date.fromisoformat(s[7]) <= day]
        city_bikes = [b for b in bikes_by_city[city] if date.fromisoformat(b[6]) <= day]
        if len(open_st) < 2 or not city_bikes:
            continue
        w = [POPULARITY[s[0] - 1] for s in open_st]
        start = rng.choices(open_st, weights=w)[0]
        if rng.random() < 0.12:
            end = start  # round trip
        else:
            others = [s for s in open_st if s is not start]
            end = rng.choices(others, weights=[POPULARITY[s[0] - 1] for s in others])[0]
        bike = rng.choice(city_bikes)
        electric = bike[2] == "electric"

        if start is end:
            distance = rng.uniform(1.5, 9.0)
        else:
            distance = haversine_km(start[4:6], end[4:6]) * rng.uniform(1.2, 1.6)
        speed = rng.uniform(13, 20) if electric else rng.uniform(9, 16)
        minutes = distance / speed * 60
        if rng.random() < 0.2:
            minutes += rng.uniform(10, 60)  # stops along the way
        duration = max(2, round(minutes))
        distance = round(distance, 2)

        hour = rng.choices(range(6, 23), weights=[1, 4, 6, 3, 2, 2, 3, 3, 2, 2, 3, 5, 6, 4, 3, 2, 1])[0]
        t0 = datetime(day.year, day.month, day.day, hour, rng.randint(0, 59), rng.randint(0, 59))
        t1 = t0 + timedelta(minutes=duration, seconds=rng.randint(0, 59))
        duration = int((t1 - t0).total_seconds() // 60)

        if m[5] == "pay_per_ride":
            fee = 1.0 + duration * (0.35 if electric else 0.20)
        else:
            fee = math.ceil(max(0, duration - 30) / 30) * 0.50 + (duration * 0.10 if electric else 0.0)
        trips.append([None, bike[0], m[0], start[0], end[0], t0, t1, duration, distance, round(fee, 2)])

    trips.sort(key=lambda t: (t[5], t[1]))
    trips = [(i, t[1], t[2], t[3], t[4], t[5].strftime("%Y-%m-%d %H:%M:%S"), t[6].strftime("%Y-%m-%d %H:%M:%S"),
              t[7], t[8], t[9]) for i, t in enumerate(trips, start=1)]

    # maintenance -----------------------------------------------------------
    maint = []
    # every bike currently in 'maintenance' has an open or in-progress intervention
    for b in [b for b in bikes if b[8] == "maintenance"]:
        maint.append(make_intervention(rng, b, stations, by_city, open_case=True))
    while len(maint) < 45:
        b = rng.choice(bikes)
        maint.append(make_intervention(rng, b, stations, by_city, open_case=False))
    maint.sort(key=lambda r: (r[3], r[1]))  # by reported_date, then bike_id
    maint = [(i,) + r[1:] for i, r in enumerate(maint, start=1)]

    return stations, members, bikes, trips, maint


def make_intervention(rng, bike, stations, by_city, open_case):
    issues = list(ISSUES) if bike[2] == "electric" else [k for k in ISSUES if k != "battery"]
    issue = rng.choice(issues)
    notes, lo, hi = ISSUES[issue]
    home = stations[bike[5] - 1]
    city_open = [s for s in by_city[home[2]] if s[8] != "closed"]
    station = home if rng.random() < 0.6 else rng.choice(city_open)
    earliest = max(date.fromisoformat(bike[6]) + timedelta(days=20), date.fromisoformat(station[7]))
    if open_case:
        reported = rand_date(rng, date(2025, 11, 20), date(2025, 12, 10))
        status, completed, cost = rng.choice(["open", "in_progress"]), None, None
    else:
        reported = rand_date(rng, earliest, date(2025, 12, 5))
        completed = iso(reported + timedelta(days=rng.choice([0, 1, 1, 2, 3, 5, 8, 12])))
        status, cost = "closed", round(rng.uniform(lo, hi), 2)
    # first element is a placeholder id, replaced after sorting
    return (0, bike[0], station[0], iso(reported), completed, issue, rng.choice(notes), cost, status)


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------

def write_zip(path, entries):
    """entries: list of (arcname, bytes). Fixed timestamps keep the archive reproducible."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries:
            info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)


def csv_bytes(header, rows):
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else v for v in r])
    return buf.getvalue().encode("utf-8")


def build():
    rng = random.Random(SEED)
    data = dict(zip(TABLES, generate(rng)))

    # clean rebuild
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)
    if EXPORT_DIR.exists():
        shutil.rmtree(EXPORT_DIR)
    DESC_DIR.mkdir(parents=True)
    EXPORT_DIR.mkdir()

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    for ddl in SCHEMA:
        con.execute(ddl)
    for t in TABLES:
        rows = data[t]
        con.executemany(f"INSERT INTO {t} VALUES ({','.join('?' * len(rows[0]))})", rows)
    con.commit()
    con.execute("VACUUM")
    con.close()

    # BIRD-style descriptions
    header = ["original_column_name", "column_name", "column_description", "data_format", "value_description"]
    for t in TABLES:
        (DESC_DIR / f"{t}.csv").write_bytes(csv_bytes(header, DESCRIPTIONS[t]))

    con = sqlite3.connect(DB_PATH)
    # SQL dump. iterdump() emits tables alphabetically; regroup them parent-first
    # so the dump also loads with PRAGMA foreign_keys=ON.
    per_table = {t: [] for t in TABLES}
    for stmt in con.iterdump():
        m = re.match(r'(?:CREATE TABLE "?|INSERT INTO ")(\w+)', stmt)
        if m and m.group(1) in per_table:
            per_table[m.group(1)].append(stmt)
        elif stmt not in ("BEGIN TRANSACTION;", "COMMIT;"):
            raise RuntimeError(f"unexpected dump statement: {stmt[:60]}")
    dump = ["BEGIN TRANSACTION;"] + [s for t in TABLES for s in per_table[t]] + ["COMMIT;"]
    (EXPORT_DIR / f"{DB_ID}.sql").write_text("\n".join(dump) + "\n", encoding="utf-8")
    # CSV zip
    tables = {}
    for t in TABLES:
        cur = con.execute(f"SELECT * FROM {t} ORDER BY rowid")
        tables[t] = ([d[0] for d in cur.description], cur.fetchall())
    con.close()
    write_zip(EXPORT_DIR / f"{DB_ID}_csv.zip", [(f"{t}.csv", csv_bytes(*tables[t])) for t in TABLES])
    # sqlite + descriptions zip (files at the archive root)
    entries = [(f"{DB_ID}.sqlite", DB_PATH.read_bytes())]
    entries += [(f"database_description/{t}.csv", (DESC_DIR / f"{t}.csv").read_bytes()) for t in TABLES]
    write_zip(EXPORT_DIR / f"{DB_ID}.zip", entries)
    # xlsx
    write_xlsx(EXPORT_DIR / f"{DB_ID}.xlsx", tables)


def write_xlsx(path, tables):
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font
    except ImportError:
        print("WARNING: openpyxl not available, xlsx skipped. "
              "Run with: uv run --no-project --with openpyxl python make_toy_db.py", file=sys.stderr)
        return
    wb = Workbook()
    wb.remove(wb.active)
    for t in TABLES:
        cols, rows = tables[t]
        ws = wb.create_sheet(t)
        ws.append(cols)
        for c in ws[1]:
            c.font = Font(bold=True)
        for r in rows:
            ws.append(list(r))  # dates stay ISO strings, NULL stays an empty cell
        ws.freeze_panes = "A2"
        for i, col in enumerate(cols, start=1):
            width = max(len(str(col)), *(len(str(r[i - 1])) for r in rows if r[i - 1] is not None))
            ws.column_dimensions[ws.cell(1, i).column_letter].width = min(width + 2, 40)
    fixed = datetime(*FIXED_ZIP_TIME)
    wb.properties.created = fixed
    wb.properties.modified = fixed
    wb.properties.creator = "make_toy_db.py"
    buf = io.BytesIO()
    wb.save(buf)
    # re-pack with fixed timestamps so the xlsx is reproducible as well
    # (openpyxl stamps dcterms:modified with the current time on save)
    stamp = fixed.strftime("%Y-%m-%dT%H:%M:%SZ").encode()
    entries = []
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as src:
        for n in src.namelist():
            data = src.read(n)
            if n == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*(</dcterms:modified>)", rb"\g<1>" + stamp + rb"\g<2>", data)
            entries.append((n, data))
    write_zip(path, entries)


# --------------------------------------------------------------------------
# Verification (fresh connection on the final file)
# --------------------------------------------------------------------------

def verify():
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(("  OK   " if cond else "  FAIL ") + msg)

    print(f"Verifying {DB_PATH}")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    check(con.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "PRAGMA integrity_check = ok")
    fkc = con.execute("PRAGMA foreign_key_check").fetchall()
    check(fkc == [], f"PRAGMA foreign_key_check returned {len(fkc)} rows")

    counts = {}
    for t in TABLES:
        counts[t] = con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        check(30 <= counts[t] <= 300, f"{t}: {counts[t]} rows")
        for fk in con.execute(f"PRAGMA foreign_key_list({t})"):
            ref, frm, to = fk[2], fk[3], fk[4]
            orphans = con.execute(
                f"SELECT COUNT(*) FROM {t} c LEFT JOIN {ref} p ON c.{frm} = p.{to} "
                f"WHERE c.{frm} IS NOT NULL AND p.{to} IS NULL").fetchone()[0]
            check(orphans == 0, f"FK {t}.{frm} -> {ref}.{to}: {orphans} orphans")
        cols = [r[1] for r in con.execute(f"PRAGMA table_info({t})")]
        with open(DESC_DIR / f"{t}.csv", newline="", encoding="utf-8") as f:
            desc = list(csv.reader(f))
        check(desc[0] == ["original_column_name", "column_name", "column_description", "data_format",
                          "value_description"] and [r[0] for r in desc[1:]] == cols,
              f"database_description/{t}.csv matches table_info ({len(cols)} columns)")

    date_cols = [("stations", "opened_date"), ("members", "join_date"), ("bikes", "purchase_date"),
                 ("trips", "start_time"), ("trips", "end_time"),
                 ("maintenance", "reported_date"), ("maintenance", "completed_date")]
    bad = sum(con.execute(f"SELECT COUNT(*) FROM {t} WHERE {c} IS NOT NULL AND {c} NOT LIKE '2025-%'").fetchone()[0]
              for t, c in date_cols)
    check(bad == 0, f"all date values are in 2025 ({bad} outside)")
    check(con.execute("SELECT COUNT(*) FROM trips t JOIN members m USING(member_id) "
                      "WHERE t.start_time < m.join_date").fetchone()[0] == 0, "no trip before member join_date")
    check(con.execute("SELECT COUNT(*) FROM trips WHERE end_time <= start_time").fetchone()[0] == 0,
          "end_time > start_time for every trip")
    check(con.execute("SELECT COUNT(*) FROM bikes WHERE (bike_type='classic') <> (battery_capacity IS NULL)")
          .fetchone()[0] == 0, "battery_capacity NULL exactly for classic bikes")
    con.close()

    size = DB_PATH.stat().st_size
    check(size < 1_000_000, f"sqlite size {size} bytes < 1 MB")

    # exports
    mem = sqlite3.connect(":memory:")
    mem.execute("PRAGMA foreign_keys = ON")  # the dump must load in FK order
    mem.executescript((EXPORT_DIR / f"{DB_ID}.sql").read_text(encoding="utf-8"))
    check(all(mem.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] == counts[t] for t in TABLES),
          "bikeshare_toy.sql reloads with identical row counts")
    check(mem.execute("PRAGMA foreign_key_check").fetchall() == [], "reloaded dump passes foreign_key_check")
    mem.close()
    with zipfile.ZipFile(EXPORT_DIR / f"{DB_ID}_csv.zip") as z:
        names = z.namelist()
        same = all(len(list(csv.reader(io.StringIO(z.read(f"{t}.csv").decode())))) == counts[t] + 1 for t in TABLES)
        check(names == [f"{t}.csv" for t in TABLES] and same, f"bikeshare_toy_csv.zip: {names}")
    with zipfile.ZipFile(EXPORT_DIR / f"{DB_ID}.zip") as z:
        print(f"  ..   bikeshare_toy.zip: {z.namelist()}")
    xlsx = EXPORT_DIR / f"{DB_ID}.xlsx"
    if xlsx.exists():
        try:
            from openpyxl import load_workbook
            wb = load_workbook(xlsx, read_only=True)
            check(wb.sheetnames == TABLES and all(wb[t].max_row == counts[t] + 1 for t in TABLES),
                  f"bikeshare_toy.xlsx sheets {wb.sheetnames} with matching row counts")
            wb.close()
        except ImportError:
            print("  ..   openpyxl not available, xlsx not re-read")
    else:
        check(False, "bikeshare_toy.xlsx missing")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    build()
    sys.exit(0 if verify() else 1)
