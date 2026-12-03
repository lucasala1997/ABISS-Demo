# bikeshare_toy

Database giocattolo per la demo live di ABISS (ICDE 2027). Rappresenta una piccola società regionale di bike sharing con 30 stazioni in quattro città siciliane: Palermo, Catania, Messina e Siracusa. Tutte le date sono del 2025.

## Tabelle

| Tabella | Righe | Contenuto | Chiavi esterne |
|---|---:|---|---|
| `stations` | 30 | stazioni: città, indirizzo, coordinate, `capacity` (numero di stalli), `status` | nessuna (tabella radice) |
| `members` | 80 | iscritti: anno di nascita, città, `plan`, `membership_fee`, `status` | nessuna (tabella radice) |
| `bikes` | 60 | bici classiche ed elettriche: `battery_capacity` (Wh), `price` d'acquisto, `status` | `home_station_id` → `stations` |
| `trips` | 300 | corse marzo-ottobre 2025: `duration_min`, `distance_km`, `fee` | `bike_id` → `bikes`, `member_id` → `members`, `start_station_id` / `end_station_id` → `stations` |
| `maintenance` | 45 | interventi in officina: `issue_type`, `cost`, `status` | `bike_id` → `bikes`, `station_id` → `stations` |

## Punti che invitano all'ambiguità

- **Due stazioni per corsa.** "Le corse da/di Politeama" può riferirsi a `start_station_id` o a `end_station_id`. 29 corse sono andata e ritorno (partenza = arrivo).
- **Due capacità.** `stations.capacity` conta gli stalli, `bikes.battery_capacity` sono Wh, ed è NULL per le bici classiche.
- **Prezzo, tariffa, costo.** `bikes.price` (acquisto della bici), `trips.fee` (pagata per la corsa), `members.membership_fee` (abbonamento, mensile o annuale secondo il piano), `maintenance.cost` (riparazione). "Fee" da sola è ambigua.
- **Quattro colonne `status`**, con valori in parte sovrapposti: in `stations` (`active`, `maintenance`, `closed`), `bikes` (`available`, `in_use`, `maintenance`, `retired`), `members` (`active`, `suspended`, `cancelled`) e `maintenance` (`open`, `in_progress`, `closed`).
- **Due città.** `members.city` (residenza) e `stations.city`. 20 corse partono da una città diversa da quella dell'iscritto.
- **Nomi duplicati.** "Piazza Duomo" esiste sia a Catania sia a Messina; "Teatro Massimo" (Palermo) e "Teatro Bellini" (Catania) sono facili da confondere.
- **Parole vaghe su colonne numeriche.**
  - "corse lunghe": per `duration_min` o per `distance_km`? Le due colonne non danno lo stesso ordinamento.
  - "stazioni affollate": per numero di corse o per `capacity`?
  - "bici costose": `price`.
  - "iscritti giovani": `birth_year`.
  - "iscritti recenti": `join_date`.
- **`home_station_id`** è la stazione di assegnazione della bici, non quella in cui si trova adesso.

## Informazioni mancanti di proposito (domande senza risposta)

- Non ci sono dati meteo.
- Nessun legame fra `maintenance` e l'iscritto che ha segnalato il guasto: non c'è una colonna membro e manca il link alla corsa.
- Non sono registrati né il tecnico né l'officina che ha eseguito la riparazione.
- Non c'è un ricavo per stazione già calcolato. Si può solo stimare sommando `trips.fee` per stazione, ma resta ambiguo se attribuirlo alla stazione di partenza o a quella di arrivo, e gli abbonamenti non sono legati a nessuna stazione.
- Mancano valutazioni e feedback sulle corse, il percorso GPS e il livello di batteria durante la corsa.
- Mancano sesso, email e telefono degli iscritti; della data di nascita c'è solo l'anno.
- Mancano la data di chiusura della stazione chiusa, quella di dismissione delle bici `retired` e gli orari di apertura.

## Struttura dei file

```
bikeshare_toy/bikeshare_toy.sqlite          # letto da ABISS (<root>/<db_id>/<db_id>.sqlite)
bikeshare_toy/database_description/*.csv    # descrizione delle colonne in formato BIRD
exports/bikeshare_toy.sql                   # dump SQL (CREATE TABLE con chiavi e INSERT, ordine padre-figlio)
exports/bikeshare_toy_csv.zip               # un CSV per tabella, con intestazione
exports/bikeshare_toy.xlsx                  # un foglio per tabella
exports/bikeshare_toy.zip                   # bikeshare_toy.sqlite + database_description/ alla radice dell'archivio
```

## Rigenerazione

```
uv run --no-project --with openpyxl python toy_db/make_toy_db.py
```

Lo script usa il seme fisso 2027 e non legge l'orologio di sistema. Cancella e ricrea tutti i file elencati sopra. I dati sono sempre gli stessi; i file risultano identici byte per byte se le versioni di Python, SQLite e openpyxl non cambiano. Alla fine esegue le verifiche:

- `integrity_check` e `foreign_key_check`;
- nessuna chiave esterna orfana;
- numero di righe e tutte le date nel 2025;
- dimensione del file sqlite sotto 1 MB;
- ricaricamento del dump SQL, poi lettura del CSV zip e dell'xlsx.

Senza openpyxl lo script usa solo la libreria standard: genera tutto tranne l'xlsx e quindi la verifica dell'xlsx fallisce (codice di uscita 1).

## Uso con ABISS

ABISS tratta come database ogni sottocartella della root (`get_db_ids` usa `os.listdir`). Con root `toy_db` anche `exports/` verrebbe presa per un database, quindi va passato `--db_ids bikeshare_toy healthtech_toy` (oppure uno solo dei due).

**Ordine di rigenerazione:** prima `make_toy_db.py`, poi `make_healthtech_toy.py`. Lo script di bikeshare svuota tutta la cartella `exports/` e cancellerebbe gli export di healthtech; lo script di healthtech invece tocca solo i propri file.

---

# healthtech_toy

Database aziendale di Nexora, una società health-tech italiana fittizia di medie dimensioni che vende moduli software e dispositivi connessi a cliniche e ospedali. Lo stile è quello dei database aziendali di Spider. Nomi di persone, clienti e prodotti sono inventati. Non ci sono dati di pazienti né dati sanitari: i clienti sono organizzazioni e i ticket parlano di software e dispositivi. Le colonne di stato fotografano la situazione al **15/12/2025**.

## Tabelle

| Tabella | Righe | Contenuto | Chiavi esterne |
|---|---:|---|---|
| `departments` | 30 | team con funzione, città e `region` della sede, centro di costo, budget | nessuna (radice) |
| `employees` | 116 | dipendenti: `job_title`, `job_level`, `birth_year`, `hire_date`, `salary` | `department_id` → `departments`, `manager_id` → `employees` (auto-riferimento; NULL solo per il CEO) |
| `products` | 36 | 20 moduli software e 16 dispositivi: `version`, `list_price`, `monthly_fee` | nessuna (radice) |
| `customers` | 60 | ospedali, cliniche, centri diagnostici, laboratori: `region`, `beds`, `status` | `account_owner_id` → `employees` |
| `contracts` | 105 | un prodotto per contratto: sconto, prezzi, tre date, `status` | `customer_id`, `product_id`, `signed_by_id` → `employees` |
| `device_deployments` | 122 | singole unità installate: `site_department`, `firmware_version` | `contract_id`, `installed_by_id` → `employees` |
| `invoices` | 289 | fatture una tantum e ricorrenti: tre date, `amount` e `vat_amount` | `contract_id` |
| `support_tickets` | 200 | ticket su software e dispositivi | `customer_id`, `product_id`, `deployment_id` (può essere NULL), `assigned_to_id` → `employees` |

Le date degli eventi sono tutte nel 2025, con due eccezioni volute: `employees.hire_date` va dal 2010 al 2025 (serve per l'anzianità) e `contracts.end_date` arriva fino al 2028 (contratti pluriennali). Poiché anche le scadenze delle fatture devono cadere nel 2025, 7 contratti iniziati a fine anno non hanno ancora fatture.

## Punti che invitano all'ambiguità

- **Più date per lo stesso oggetto.**
  - Contratto: `signed_date`, `start_date`, `end_date`.
  - Fattura: `issue_date`, `due_date`, `paid_date`. 65 fatture sono pagate dopo la scadenza e 54 non sono pagate.
- **Più importi.**
  - `products.list_price` è il prezzo di listino.
  - `contracts.unit_price` è il prezzo scontato, con `discount_pct`: 94 contratti su 105 hanno uno sconto.
  - `monthly_fee` esiste in due tabelle: in `products` è il canone di listino per unità, in `contracts` è il canone totale del contratto.
  - `contracts.total_value` è il valore del contratto, `invoices.amount` è l'importo netto e `vat_amount` l'IVA.
  - Anche `departments.annual_budget` e `employees.salary` sono importi.
- **`region` in due tabelle,** con lo stesso vocabolario: sede del team (`departments.region`) e cliente (`customers.region`). Per 34 clienti su 60 l'account owner lavora in una regione diversa da quella del cliente.
- **Responsabili diversi.**
  - `employees.manager_id` è il capo diretto.
  - `customers.account_owner_id` è il commerciale che segue il cliente oggi.
  - `contracts.signed_by_id` è chi ha firmato il contratto: in 34 contratti non è l'account owner attuale.
  - Nei ticket ci sono anche `assigned_to_id` e, nelle installazioni, `installed_by_id`.
- **"Clienti attivi".** Si può leggere in tre modi, che danno conteggi diversi:
  - `customers.status = 'active'`: 42 clienti;
  - contratto in corso per date: 43, perché i contratti `terminated` conservano la `end_date` originale;
  - almeno un ticket negli ultimi 3 mesi: 36.
- **"Dipendenti senior".** Può voler dire:
  - per età (`birth_year`);
  - per anzianità (`hire_date`);
  - per livello (`job_level` ≥ 3), che non coincide con "Senior" nel `job_title`: 28 contro 65, e 14 dipendenti di livello ≥ 3 sono stati assunti dal 2022.
- **"Versione".** `products.version` è la release del software o la revisione hardware; `device_deployments.firmware_version` è il firmware della singola unità.
- **"Department".** I team dell'azienda (`departments`) e il reparto ospedaliero del cliente (`device_deployments.site_department`).
- **Sette colonne `status`** con valori diversi:
  - contratti: `signed`, `active`, `expired`, `terminated`;
  - fatture: `paid`, `pending`, `overdue`, `cancelled`;
  - clienti: `active`, `churned`, `prospect`;
  - ticket: `open`, `in_progress`, `resolved`, `closed`;
  - prodotti: `active`, `beta`, `discontinued`;
  - dipendenti: `active`, `on_leave`, `terminated`;
  - unità installate: `active`, `faulty`, `returned`.

## Informazioni mancanti di proposito

- Non c'è profitto né costo del venduto: nessun costo sui prodotti.
- Non c'è un punteggio di soddisfazione dei clienti, né un feedback sui ticket.
- Non c'è lo storico degli stipendi: c'è solo lo stipendio attuale.
- Nessun legame tra ticket e fattura; si incontrano solo passando dal cliente o dal prodotto.
- Non ci sono dati sui concorrenti.
- Mancano anche:
  - le date di cessazione dei contratti `terminated` e dei dipendenti `terminated`;
  - le ore lavorate sui ticket;
  - i referenti dei clienti;
  - i pagamenti parziali.

## Rigenerazione

```
uv run --no-project --with openpyxl python toy_db/make_healthtech_toy.py
```

Lo script usa il seme fisso 2027 e ricrea solo `healthtech_toy/` e i quattro file `exports/healthtech_toy*`. Poi esegue le stesse verifiche di bikeshare, più queste:

- ordine delle date;
- una CTE ricorsiva che dal CEO raggiunge tutti i dipendenti;
- l'assenza delle parole "patient"/"paziente".

Stampa anche i conteggi che mostrano le ambiguità.

---

# manufacturing_toy

Il lato produzione e catena di fornitura di Nexora, la stessa società health-tech italiana fittizia di `healthtech_toy`: fornitori, componenti, distinta base, ordini di acquisto, lotti di produzione, controlli qualità e giacenze di magazzino. I 16 dispositivi hanno gli **stessi `sku` e nome** di `healthtech_toy.products` (da HW-201 a HW-216, letti dallo sqlite di healthtech), ma non c'è nessuna chiave esterna tra i due database: il legame è solo per valore (`product_sku`, `product_name`). Nomi di fornitori e ispettori sono inventati (gli ispettori sono solo codici `QC-NN`). Non ci sono dati di pazienti né dati sanitari. Le colonne di stato fotografano la situazione al **15/12/2025**.

## Tabelle

| Tabella | Righe | Contenuto | Chiavi esterne |
|---|---:|---|---|
| `suppliers` | 36 | fornitori in 8 paesi: tipo, categoria principale, termini di pagamento, `quality_rating`, `status` | nessuna (radice) |
| `components` | 90 | componenti in 9 categorie: `standard_cost`, `last_purchase_price`, `lead_time_days`, `status` | `preferred_supplier_id` → `suppliers` |
| `bill_of_materials` | 236 | righe di distinta: dispositivo (`product_sku`, `product_name`) ↔ componente, `quantity_per_unit` | `component_id` → `components` |
| `purchase_orders` | 260 | un componente per ordine: tre date, due quantità, `unit_price`, `total_amount` | `supplier_id` → `suppliers`, `component_id` → `components` |
| `production_batches` | 110 | lotti di dispositivi: tre date, unità pianificate/prodotte/scartate, linea | nessuna |
| `quality_checks` | 203 | controlli su lotti (163) e controlli in ingresso su ordini (40) | `batch_id` → `production_batches` (può essere NULL), `purchase_order_id` → `purchase_orders` (può essere NULL) |
| `warehouse_stock` | 153 | giacenza per componente e magazzino (Bologna, Napoli, Milano) | `component_id` → `components` |

In totale 1088 righe. Le date degli eventi sono tutte nel 2025 (ordini, lotti, controlli, movimenti di magazzino; anche le `expected_date` sono tagliate al 31/12), con una eccezione voluta: `suppliers.qualified_since` va dal 2015 al 2025. Le chiavi si deducono dai nomi (`supplier_id`, `component_id`, `batch_id`, `purchase_order_id`).

## Punti che invitano all'ambiguità

- **Più date per lo stesso oggetto.**
  - Ordine: `order_date`, `expected_date`, `received_date`. 79 ordini arrivano dopo la data promessa (43 con più di 7 giorni), 147 in tempo o prima, 5 sono ancora `open` oltre `expected_date` (in ritardo, ma nessuno stato lo dice).
  - Lotto: `start_date`, `expected_end_date`, `end_date` (NULL finché il lotto non è finito).
- **Più quantità e più prezzi.**
  - `quantity_ordered` e `quantity_received`: 27 ordini `received` hanno una quantità diversa dall'ordinata; per i 9 `partially_received` `received_date` è la prima consegna.
  - Costo di un componente: `components.standard_cost` (pianificato a inizio 2025), `components.last_purchase_price` (ultimo ordine non annullato), `purchase_orders.unit_price` (prezzo di ogni ordine); 129 ordini costano più dello standard. `total_amount` usa la quantità ordinata, non la ricevuta.
  - Unità: `units_planned`, `units_produced` (scarti compresi), `units_scrapped`; i buoni sono prodotti meno scartati. `warehouse_stock` ha `quantity_on_hand`, `quantity_reserved` (in 24 righe supera la giacenza), `reorder_level`.
- **"Difettoso" è vago.** Non c'è una colonna "difettoso": si può leggere come `units_scrapped` > 0 (58 lotti), scarto sopra il 5% (14 lotti), lotto `on_hold` (5), lotto con un controllo `fail` (20, ma 15 dei controlli falliti sono su lotti non `on_hold`), oppure `units_failed` > 0 nei controlli, anche quando il `result` è `pass` (46 casi, entro tolleranza).
- **Due vocabolari di `status` e `result`.**
  - Ordini: `open`, `partially_received`, `received`, `cancelled`.
  - Lotti: `planned`, `in_progress`, `completed`, `on_hold`, `cancelled`.
  - Controlli (`result`): `pass`, `conditional`, `fail`. Giacenze: `ok`, `low`, `out_of_stock`.
  - Fornitori: `approved`, `probation`, `blocked`. Componenti: `active`, `phase_out`, `obsolete`. Righe di distinta: `released`, `superseded`.
- **"Fornitore di un componente".** `components.preferred_supplier_id` è quello abituale, `purchase_orders.supplier_id` quello realmente usato: in 46 ordini sono diversi.
- **Stato di giacenza non affidabile.** `warehouse_stock.status` lo scrive un job notturno: in 11 righe è `ok` anche se `quantity_on_hand` è sotto `reorder_level`. "Disponibile" = `on_hand` meno `reserved`, e non coincide con `status`.
- **"Qualità di un fornitore".** `suppliers.quality_rating` è un giudizio unico, non calcolato dai `quality_checks`; i controlli in ingresso sono su ordini, quindi si arriva al fornitore passando da `purchase_orders`.
- **"Prodotto".** Qui un dispositivo è `product_sku`/`product_name` (testo, senza tabella `products`); in `healthtech_toy` è `products.product_id`. Il join tra i due database si fa su `sku` o nome, non su un id.

## Informazioni mancanti di proposito

- Nessun contatto dei fornitori (referenti, email, telefono) e nessun indirizzo oltre al paese e alla città.
- Nessun costo di spedizione, dazio o valuta per ordine: `unit_price` è sempre in EUR.
- Nessuna causa o tipo di difetto sugli scarti e sui controlli falliti, né un costo del lotto (manodopera, macchine).
- Nessun legame tra lotti e numeri di serie delle unità installate (`healthtech_toy.device_deployments`), né tra componenti e lotti effettivamente usati.
- Nessun pagamento dei fornitori e nessuna fattura passiva.
- Nessun prezzo di vendita: i prezzi dei dispositivi stanno solo in `healthtech_toy.products`.
- Nessun nome di persona (nemmeno degli ispettori) e nessun dato storico oltre il 2025.

## Verifiche (interrogazioni di controllo)

Eseguite dallo script su una connessione di sola lettura, più un confronto con healthtech:

- `PRAGMA integrity_check` = `ok` e `PRAGMA foreign_key_check` vuoto: ogni chiave esterna trova il suo genitore.
- Righe per tabella: `suppliers` 36, `components` 90, `bill_of_materials` 236, `purchase_orders` 260, `production_batches` 110, `quality_checks` 203, `warehouse_stock` 153.
- `bill_of_materials` copre tutti i 16 dispositivi (13-16 righe ciascuno, 65 componenti diversi usati); `production_batches` ne usa 16 su 16 (HW-216, `discontinued`, solo 4 lotti e solo fino a giugno).
- Con `ATTACH 'healthtech_toy/healthtech_toy.sqlite' AS h`: 16 coppie `product_sku`/`product_name` su 16 coincidono con `h.products` (`product_type = 'device'`), sia nella distinta sia nei lotti.
- Date: tutte nel 2025 (eccezione `qualified_since`); `order_date` ≤ `expected_date`, nessun ordine fatto o ricevuto dopo il 15/12/2025; `received_date` è NULL esattamente quando `quantity_received` = 0; nessun controllo prima dell'inizio del lotto o dell'arrivo della merce; `units_scrapped` ≤ `units_produced`.
- Nessuna parola "patient"/"paziente"; sqlite sotto 1 MB (140 KB); il dump `.sql` si ricarica con le chiavi attive.

## File per il video: `exports/nexora.zip`

Contiene esattamente due file sqlite, copie dei due database giocattolo: `healthtech.sqlite` e `manufacturing.sqlite` (senza `_toy`). Caricato in una sola chiamata, il gateway crea la collezione `nexora` con i database `healthtech` e `manufacturing`. Il controllo con `convert_any` (`gateway/abiss_gateway/convert.py`) dà 2 database, nessun avviso: `healthtech` 8 tabelle, `manufacturing` 7 tabelle. Le chiavi sono già dichiarate nei file sqlite, quindi il convertitore non ne deve dedurre nessuna (`inferred_keys` vuoto); sono comunque deducibili dai nomi delle colonne.

## Rigenerazione

```
uv run --no-project --with openpyxl python toy_db/make_manufacturing_toy.py
```

Va eseguito **dopo** `make_healthtech_toy.py`, perché legge da `healthtech_toy/healthtech_toy.sqlite` i 16 dispositivi (e lo copia in `nexora.zip`). Usa il seme fisso 2027 e ricrea solo `manufacturing_toy/` e i cinque file `exports/manufacturing_toy*` e `exports/nexora.zip`; gli altri export non vengono toccati. Poi esegue le verifiche descritte sopra e stampa i conteggi che mostrano le ambiguità.
