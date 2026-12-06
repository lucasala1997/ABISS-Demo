# bikeshare_toy

A toy database for the live demo of ABISS (ICDE 2027). It models a small regional bike-sharing company with 30 stations in four Sicilian cities: Palermo, Catania, Messina and Siracusa. All dates are in 2025.

## Tables

| Table | Rows | Content | Foreign keys |
|---|---:|---|---|
| `stations` | 30 | stations: city, address, coordinates, `capacity` (number of docks), `status` | none (root table) |
| `members` | 80 | members: birth year, city, `plan`, `membership_fee`, `status` | none (root table) |
| `bikes` | 60 | classic and electric bikes: `battery_capacity` (Wh), purchase `price`, `status` | `home_station_id` → `stations` |
| `trips` | 300 | trips from March to October 2025: `duration_min`, `distance_km`, `fee` | `bike_id` → `bikes`, `member_id` → `members`, `start_station_id` / `end_station_id` → `stations` |
| `maintenance` | 45 | workshop repairs: `issue_type`, `cost`, `status` | `bike_id` → `bikes`, `station_id` → `stations` |

## Points that invite ambiguity

- **Two stations per trip.** "The trips from/of Politeama" can refer to `start_station_id` or to `end_station_id`. 29 trips are round trips (start = end).
- **Two capacities.** `stations.capacity` counts docks, `bikes.battery_capacity` is in Wh, and it is NULL for classic bikes.
- **Price, fee, cost.** `bikes.price` (purchase of the bike), `trips.fee` (paid for the trip), `members.membership_fee` (subscription, monthly or yearly depending on the plan), `maintenance.cost` (repair). "Fee" alone is ambiguous.
- **Four `status` columns**, with partly overlapping values: in `stations` (`active`, `maintenance`, `closed`), `bikes` (`available`, `in_use`, `maintenance`, `retired`), `members` (`active`, `suspended`, `cancelled`) and `maintenance` (`open`, `in_progress`, `closed`).
- **Two cities.** `members.city` (residence) and `stations.city`. 20 trips start in a city other than the member's.
- **Duplicate names.** "Piazza Duomo" exists both in Catania and in Messina; "Teatro Massimo" (Palermo) and "Teatro Bellini" (Catania) are easy to confuse.
- **Vague words on numeric columns.**
  - "long trips": by `duration_min` or by `distance_km`? The two columns do not give the same ordering.
  - "busy stations": by number of trips or by `capacity`?
  - "expensive bikes": `price`.
  - "young members": `birth_year`.
  - "recent members": `join_date`.
- **`home_station_id`** is the station the bike is assigned to, not the one where it is now.

## Information missing on purpose (unanswerable questions)

- There are no weather data.
- No link between `maintenance` and the member who reported the fault: there is no member column and no link to the trip.
- Neither the technician nor the workshop that made the repair is recorded.
- There is no precomputed revenue per station. It can only be estimated by summing `trips.fee` per station, but whether to credit the start or the end station stays ambiguous, and memberships are tied to no station.
- Ratings and feedback on trips, the GPS track and the battery level during the trip are missing.
- Members' gender, e-mail and phone are missing; of the birth date only the year is kept.
- The closing date of the closed station, the decommissioning date of `retired` bikes and opening hours are missing.

## Files

```
bikeshare_toy/bikeshare_toy.sqlite          # read by ABISS (<root>/<db_id>/<db_id>.sqlite)
bikeshare_toy/database_description/*.csv    # column descriptions in BIRD's format
exports/bikeshare_toy.sql                   # SQL dump (CREATE TABLE with keys and INSERT, parents before children)
exports/bikeshare_toy_csv.zip               # one CSV per table, with a header
exports/bikeshare_toy.xlsx                  # one sheet per table
exports/bikeshare_toy.zip                   # bikeshare_toy.sqlite + database_description/ at the root of the archive
```

## Regeneration

```
uv run --no-project --with openpyxl python toy_db/make_toy_db.py
```

The script uses the fixed seed 2027 and does not read the system clock. It deletes and recreates every file listed above. The data are always the same; the files are byte-for-byte identical as long as the versions of Python, SQLite and openpyxl do not change. At the end it runs these checks:

- `integrity_check` and `foreign_key_check`;
- no orphan foreign key;
- row counts, and every date in 2025;
- size of the SQLite file under 1 MB;
- reload of the SQL dump, then a read of the CSV zip and of the xlsx.

Without openpyxl the script uses the standard library only: it generates everything except the xlsx, so the xlsx check fails (exit code 1).

## Use with ABISS

ABISS treats every subfolder of the root as a database (`get_db_ids` uses `os.listdir`). With `toy_db` as the root, `exports/` would also be taken for a database, so pass `--db_ids bikeshare_toy healthtech_toy` (or one of the two).

**Regeneration order:** first `make_toy_db.py`, then `make_healthtech_toy.py`. The bikeshare script empties the whole `exports/` folder and would delete the healthtech exports; the healthtech script touches only its own files.

---

# healthtech_toy

The company database of Nexora, a fictional mid-sized Italian health-tech company that sells software modules and connected devices to clinics and hospitals. Its style is that of Spider's company databases. Names of people, customers and products are invented. There are no patient data and no health data: the customers are organizations, and the tickets are about software and devices. The status columns describe the situation on **15 Dec 2025**.

## Tables

| Table | Rows | Content | Foreign keys |
|---|---:|---|---|
| `departments` | 30 | teams with function, city and `region` of their office, cost center, budget | none (root) |
| `employees` | 116 | employees: `job_title`, `job_level`, `birth_year`, `hire_date`, `salary` | `department_id` → `departments`, `manager_id` → `employees` (self-reference; NULL only for the CEO) |
| `products` | 36 | 20 software modules and 16 devices: `version`, `list_price`, `monthly_fee` | none (root) |
| `customers` | 60 | hospitals, clinics, diagnostic centers, laboratories: `region`, `beds`, `status` | `account_owner_id` → `employees` |
| `contracts` | 105 | one product per contract: discount, prices, three dates, `status` | `customer_id`, `product_id`, `signed_by_id` → `employees` |
| `device_deployments` | 122 | single installed units: `site_department`, `firmware_version` | `contract_id`, `installed_by_id` → `employees` |
| `invoices` | 289 | one-off and recurring invoices: three dates, `amount` and `vat_amount` | `contract_id` |
| `support_tickets` | 200 | tickets about software and devices | `customer_id`, `product_id`, `deployment_id` (may be NULL), `assigned_to_id` → `employees` |

The dates of events are all in 2025, with two intended exceptions: `employees.hire_date` runs from 2010 to 2025 (for seniority) and `contracts.end_date` reaches 2028 (multi-year contracts). Since invoice due dates must also fall in 2025, 7 contracts that started at the end of the year have no invoices yet.

## Points that invite ambiguity

- **Several dates for the same object.**
  - Contract: `signed_date`, `start_date`, `end_date`.
  - Invoice: `issue_date`, `due_date`, `paid_date`. 65 invoices are paid after their due date and 54 are unpaid.
- **Several amounts.**
  - `products.list_price` is the list price.
  - `contracts.unit_price` is the discounted price, with `discount_pct`: 94 of the 105 contracts have a discount.
  - `monthly_fee` exists in two tables: in `products` it is the list fee per unit, in `contracts` the total fee of the contract.
  - `contracts.total_value` is the value of the contract, `invoices.amount` the net amount and `vat_amount` the VAT.
  - `departments.annual_budget` and `employees.salary` are amounts too.
- **`region` in two tables,** with the same vocabulary: the team's office (`departments.region`) and the customer (`customers.region`). For 34 of the 60 customers the account owner works in a region other than the customer's.
- **Different people in charge.**
  - `employees.manager_id` is the direct manager.
  - `customers.account_owner_id` is the salesperson who follows the customer today.
  - `contracts.signed_by_id` is who signed the contract: in 34 contracts it is not the current account owner.
  - Tickets also have `assigned_to_id`, and deployments `installed_by_id`.
- **"Active customers".** It can be read in three ways, which give different counts:
  - `customers.status = 'active'`: 42 customers;
  - a contract running by its dates: 43, because `terminated` contracts keep their original `end_date`;
  - at least one ticket in the last 3 months: 36.
- **"Senior employees".** It can mean:
  - by age (`birth_year`);
  - by seniority (`hire_date`);
  - by level (`job_level` ≥ 3), which does not match "Senior" in the `job_title`: 28 against 65, and 14 employees of level ≥ 3 were hired from 2022 on.
- **"Version".** `products.version` is the software release or the hardware revision; `device_deployments.firmware_version` is the firmware of a single unit.
- **"Department".** The company's teams (`departments`) and the customer's hospital ward (`device_deployments.site_department`).
- **Seven `status` columns** with different values:
  - contracts: `signed`, `active`, `expired`, `terminated`;
  - invoices: `paid`, `pending`, `overdue`, `cancelled`;
  - customers: `active`, `churned`, `prospect`;
  - tickets: `open`, `in_progress`, `resolved`, `closed`;
  - products: `active`, `beta`, `discontinued`;
  - employees: `active`, `on_leave`, `terminated`;
  - installed units: `active`, `faulty`, `returned`.

## Information missing on purpose

- There is no profit and no cost of goods sold: products have no cost.
- There is no customer satisfaction score, and no feedback on tickets.
- There is no salary history: only the current salary.
- No link between tickets and invoices; they meet only through the customer or the product.
- There are no data on competitors.
- Also missing:
  - the termination dates of `terminated` contracts and of `terminated` employees;
  - the hours worked on tickets;
  - the customers' contact persons;
  - partial payments.

## Regeneration

```
uv run --no-project --with openpyxl python toy_db/make_healthtech_toy.py
```

The script uses the fixed seed 2027 and recreates only `healthtech_toy/` and the four files `exports/healthtech_toy*`. Then it runs the same checks as bikeshare, plus these:

- the order of the dates;
- a recursive CTE that reaches every employee from the CEO;
- the absence of the words "patient"/"paziente".

It also prints the counts that show the ambiguities.

---

# manufacturing_toy

The production and supply-chain side of Nexora, the same fictional Italian health-tech company as `healthtech_toy`: suppliers, components, bill of materials, purchase orders, production batches, quality checks and warehouse stock. The 16 devices have the **same `sku` and name** as `healthtech_toy.products` (HW-201 to HW-216, read from the healthtech SQLite file), but there is no foreign key between the two databases: the link is by value only (`product_sku`, `product_name`). Names of suppliers and inspectors are invented (inspectors are only codes `QC-NN`). There are no patient data and no health data. The status columns describe the situation on **15 Dec 2025**.

## Tables

| Table | Rows | Content | Foreign keys |
|---|---:|---|---|
| `suppliers` | 36 | suppliers in 8 countries: type, main category, payment terms, `quality_rating`, `status` | none (root) |
| `components` | 90 | components in 9 categories: `standard_cost`, `last_purchase_price`, `lead_time_days`, `status` | `preferred_supplier_id` → `suppliers` |
| `bill_of_materials` | 236 | bill-of-materials lines: device (`product_sku`, `product_name`) ↔ component, `quantity_per_unit` | `component_id` → `components` |
| `purchase_orders` | 260 | one component per order: three dates, two quantities, `unit_price`, `total_amount` | `supplier_id` → `suppliers`, `component_id` → `components` |
| `production_batches` | 110 | batches of devices: three dates, planned/produced/scrapped units, line | none |
| `quality_checks` | 203 | checks on batches (163) and incoming checks on orders (40) | `batch_id` → `production_batches` (may be NULL), `purchase_order_id` → `purchase_orders` (may be NULL) |
| `warehouse_stock` | 153 | stock per component and warehouse (Bologna, Napoli, Milano) | `component_id` → `components` |

1,088 rows in all. The dates of events are all in 2025 (orders, batches, checks, stock movements; the `expected_date` values are also cut at 31 Dec), with one intended exception: `suppliers.qualified_since` runs from 2015 to 2025. The keys can be inferred from the names (`supplier_id`, `component_id`, `batch_id`, `purchase_order_id`).

## Points that invite ambiguity

- **Several dates for the same object.**
  - Order: `order_date`, `expected_date`, `received_date`. 79 orders arrive after the promised date (43 by more than 7 days), 147 on time or early, 5 are still `open` past `expected_date` (late, but no status says so).
  - Batch: `start_date`, `expected_end_date`, `end_date` (NULL until the batch is finished).
- **Several quantities and prices.**
  - `quantity_ordered` and `quantity_received`: 27 `received` orders have a quantity other than the one ordered; for the 9 `partially_received` ones, `received_date` is the first delivery.
  - Cost of a component: `components.standard_cost` (planned at the start of 2025), `components.last_purchase_price` (last order not cancelled), `purchase_orders.unit_price` (price of each order); 129 orders cost more than the standard. `total_amount` uses the ordered quantity, not the received one.
  - Units: `units_planned`, `units_produced` (scrap included), `units_scrapped`; good units are produced minus scrapped. `warehouse_stock` has `quantity_on_hand`, `quantity_reserved` (above the stock in 24 rows), `reorder_level`.
- **"Defective" is vague.** There is no "defective" column: it can be read as `units_scrapped` > 0 (58 batches), scrap above 5% (14 batches), a batch `on_hold` (5), a batch with a `fail` check (20, but 15 of the failed checks are on batches that are not `on_hold`), or `units_failed` > 0 in the checks, also when the `result` is `pass` (46 cases, within tolerance).
- **Two vocabularies of `status` and `result`.**
  - Orders: `open`, `partially_received`, `received`, `cancelled`.
  - Batches: `planned`, `in_progress`, `completed`, `on_hold`, `cancelled`.
  - Checks (`result`): `pass`, `conditional`, `fail`. Stock: `ok`, `low`, `out_of_stock`.
  - Suppliers: `approved`, `probation`, `blocked`. Components: `active`, `phase_out`, `obsolete`. Bill-of-materials lines: `released`, `superseded`.
- **"Supplier of a component".** `components.preferred_supplier_id` is the usual one, `purchase_orders.supplier_id` the one actually used: they differ in 46 orders.
- **Unreliable stock status.** `warehouse_stock.status` is written by a nightly job: in 11 rows it is `ok` although `quantity_on_hand` is below `reorder_level`. "Available" = `on_hand` minus `reserved`, and it does not match `status`.
- **"Quality of a supplier".** `suppliers.quality_rating` is a single grade, not computed from `quality_checks`; the incoming checks are on orders, so the supplier is reached through `purchase_orders`.
- **"Product".** Here a device is `product_sku`/`product_name` (text, with no `products` table); in `healthtech_toy` it is `products.product_id`. The join between the two databases is on `sku` or name, not on an id.

## Information missing on purpose

- No supplier contacts (contact persons, e-mail, phone) and no address beyond country and city.
- No shipping cost, duty or currency per order: `unit_price` is always in EUR.
- No cause or type of defect on scrap and failed checks, and no cost of a batch (labor, machines).
- No link between batches and the serial numbers of the installed units (`healthtech_toy.device_deployments`), nor between components and the batches actually used.
- No payments to suppliers and no supplier invoices.
- No sale prices: device prices are only in `healthtech_toy.products`.
- No person names (not even of the inspectors) and no historical data beyond 2025.

## Checks (control queries)

Run by the script on a read-only connection, plus a comparison with healthtech:

- `PRAGMA integrity_check` = `ok` and `PRAGMA foreign_key_check` empty: every foreign key finds its parent.
- Rows per table: `suppliers` 36, `components` 90, `bill_of_materials` 236, `purchase_orders` 260, `production_batches` 110, `quality_checks` 203, `warehouse_stock` 153.
- `bill_of_materials` covers all 16 devices (13 to 16 lines each, 65 distinct components used); `production_batches` uses 16 of 16 (HW-216, `discontinued`, only 4 batches and only until June).
- With `ATTACH 'healthtech_toy/healthtech_toy.sqlite' AS h`: 16 of 16 `product_sku`/`product_name` pairs match `h.products` (`product_type = 'device'`), both in the bill of materials and in the batches.
- Dates: all in 2025 (except `qualified_since`); `order_date` ≤ `expected_date`, no order placed or received after 15 Dec 2025; `received_date` is NULL exactly when `quantity_received` = 0; no check before the start of its batch or the arrival of the goods; `units_scrapped` ≤ `units_produced`.
- No word "patient"/"paziente"; SQLite file under 1 MB (140 KB); the `.sql` dump reloads with keys enforced.

## The example upload: `exports/nexora.zip`

It holds exactly two SQLite files, copies of the two toy databases: `healthtech.sqlite` and `manufacturing.sqlite` (without `_toy`). Uploaded in one go, it makes the gateway create the collection `nexora` with the databases `healthtech` and `manufacturing`. The check with `convert_any` (`gateway/abiss_gateway/convert.py`) gives 2 databases and no warning: `healthtech` 8 tables, `manufacturing` 7 tables. The keys are already declared in the SQLite files, so the converter does not have to infer any (`inferred_keys` empty); they could be inferred from the column names anyway.

## Regeneration

```
uv run --no-project --with openpyxl python toy_db/make_manufacturing_toy.py
```

Run it **after** `make_healthtech_toy.py`, because it reads the 16 devices from `healthtech_toy/healthtech_toy.sqlite` (and copies that file into `nexora.zip`). It uses the fixed seed 2027 and recreates only `manufacturing_toy/` and five files, the four `exports/manufacturing_toy*` and `exports/nexora.zip`; the other exports are not touched. Then it runs the checks described above and prints the counts that show the ambiguities.
