# ABISS — GUI della demo, versione 2 (ICDE 2027, demo track)

> **v3 (`~/abiss-live/demo-gui-v3`)**: copia della v2 con i dati in `./data` (gitignored; copia di `ICDE 2027/demo_data`),
> servita dal gateway (`python -m abiss_gateway`, porta 8765) che risponde anche a `/api`; in dev Vite inoltra `/api` a
> `http://localhost:8765`. Con il gateway: database caricati nel menu ("Uploaded"), chip e pannello dei job, toast
> "<db> is ready · Open". Uno `.zip` di più database (come BIRD e Spider) diventa una **collezione** con il nome dato
> nel dialogo: un job solo, una chiamata di ABISS con tutti i `--db_ids`; nel menu delle collezioni compare accanto a
> BIRD e Spider, e i suoi database come `<collezione> › <db>` (id `<collezione>.<db>` nei dati, nome `<db>`). Toast
> "<collezione>: 2 databases ready · Open"; in Results, con "all databases", la tabella dei suoi database e il download
> della collezione intera nel layout di ABISS (regole dei formati e limiti: `gateway/README.md`, "Upload formats").
> Senza gateway la GUI si comporta come la v2. I test `scripts/lib/convert.test.ts` e
> `scripts/lib/traces.test.ts` leggono input della v1 fuori dal repo: girano solo con `ABISS_V1_INPUTS=<cartella ICDE 2027>`.
> Più sotto, `../demo_data/` va letto come `./data/`.

Interfaccia della demo di ABISS per il booth. È un **replay**: mostra, passo per passo, ciò che la pipeline ha
fatto davvero in un run già concluso. Non chiama nessun modello e funziona senza rete.

Tutto il contenuto (domande, SQL, voti, dialoghi, risultati) viene letto dai file in `../demo_data/`.
Nel codice non c'è nessun testo di esempio e nessun numero.

- Il progetto approvato è in [`../DESIGN_V2.md`](../DESIGN_V2.md), il piano dei lavori in [`../PLAN_V2.md`](../PLAN_V2.md).
- Le scelte fatte e il loro perché sono in [`../decision.md`](../decision.md) (da D53 a D56 per la versione 2).
- Ciò che resta da fare è in [`../TODO.md`](../TODO.md), sezione "Versione 2".
- La versione 1 è conservata in `../demo-gui-v1/` (solo come riferimento, senza `node_modules`).

## Avvio

```bash
npm install
npm run dev        # sviluppo, http://localhost:5173 (si ricarica quando cambia il JSON)
npm run build      # build statica in dist/ (copia anche i dati in dist/data/)
npm run preview    # serve dist/ su http://localhost:4173
npm test           # tutti i test (schema, import, replay, selezione, parole vietate)
npm run lint
```

Node ≥ 20. I font sono nel bundle: la pagina non fa nessuna richiesta fuori da `localhost`.

## Le cinque schermate

| Tasto | Schermata | Cosa mostra |
|---|---|---|
| `0` | Overview | i tre atti (porta il tuo database, genera e valida, benchmark in dialogo), la tassonomia, i database |
| `1` | Generate & Validate | una domanda scritta da un modello e i 10 stage che la tengono o la tolgono, con i voti del council |
| `2` | Benchmarking | il dialogo tra il sistema in prova e l'utente simulato, e che cosa succede "dietro" l'utente simulato |
| `3` | Four Modes | la stessa domanda nei quattro category mode, in quattro colonne |
| `4` | Paper Results | i numeri del paper e gli scarti per stage del run mostrato |

In ogni schermata la configurazione è una **frase con parole cliccabili** (database, sottocategoria, stile, difficoltà,
sistema, mode). La scelta resta la stessa passando da una schermata all'altra.

- **Presentation** (tasto `P`, o `?present=1`): caratteri più grandi; `→` e `←` avanzano e tornano di un passo;
  `0`–`4` cambiano schermata. Entrando in Presentation la frase si svuota e si riempie con le frecce.
  Fuori da Presentation ogni schermata si apre già sullo stato finale.
- **Barra in basso**: ricomincia, passo indietro, play/pausa, passo avanti, velocità `1×`/`4×`. Il passo è fisso:
  il run non ha misurato il tempo di una singola risposta, quindi la demo non mostra tempi.
  Il pulsante **Live** è disattivato: il suo contratto è in [`src/live/CONTRACT.md`](src/live/CONTRACT.md).
- **Reset demo** (in basso a sinistra): riporta tutto alle domande predefinite, tra un visitatore e l'altro.

| Flag | Effetto |
|---|---|
| `?present=1` | parte in Presentation |
| `?speed=4` | velocità iniziale del replay |
| `?dev=1` | mostra la versione dello schema dei dati e i badge dei contenuti segnaposto |
| `?paper=1` | dimensioni dei caratteri per le figure del paper (le figure sono ancora da rifare, vedi sotto) |
| `ABISS_DATA=/percorso/file.json` | dev e build usano un altro JSON principale, per provare un candidato senza toccare `demo_data/` |

## I dati

```
../demo_data/
  abiss_demo_data.json                               JSON principale: tassonomia, modelli, stage, database,
                                                     indice di tutte le domande, risultati del paper, testi dell'Overview
  questions/<collezione>/<database>/<sottocat>.json  traccia completa di ogni domanda (candidato, SQL, voti stage per stage)
  dialogues/<collezione>/<database>/<sottocat>.json  dialoghi del benchmark
```

Il JSON principale viene caricato all'avvio. I file di dettaglio (circa 200 MB in tutto) vengono letti solo quando
servono, uno alla volta. Ogni file è controllato con uno schema: se un campo è sbagliato, la GUI mostra il percorso
del campo e non una pagina bianca.

**I dati non si scrivono a mano.** Entrano solo con i comandi qui sotto, che partono dai file del run.

### Stato dei dati (11 nov 2026)

| Cosa | Stato |
|---|---|
| Generazione BIRD (run finale del 9 nov 2026) | importata: 5.148 domande scritte, 2.100 accettate, 11 database |
| Generazione Spider (stesso run) | importata l'11 nov: 5.148 domande scritte, 2.213 accettate, 11 database |
| Benchmark finale di BIRD (11 nov 2026) | importato: 3 sistemi in prova (i tre modelli del council), 722 domande, 11.856 dialoghi |
| Benchmark finale di Spider (11 nov 2026) | importato: 3 sistemi in prova, 779 domande, 12.792 dialoghi |
| Domande predefinite | provvisorie: vanno scelte con Luca (candidate in D56 di `../decision.md`) |
| Non ancora girati | floor, oracle, controlli del feedback, altri sistemi in prova |

I database di Spider sono in `../abiss_spider_april_and_spider/spider/test_databases` (stessi hash del run).

## Importare un run

Tutti i comandi fanno una **prova a vuoto**: dicono cosa cambierebbe e non scrivono nulla. Con `--write` scrivono,
e solo se ogni file risulta valido.

```bash
# Generazione di una collezione (pacchetto del run + cartella dei database SQLite)
npm run import:run -- --generation <pacchetto del run> --databases <cartella dei database> \
    --collection BIRD --source "ABISS final generation run on BIRD dev, 9 Nov 2026" --write

# Benchmark di una collezione (cartella dei risultati; può contenere anche i file di un'altra collezione)
npm run import:run -- --benchmark <cartella dei risultati> --collection BIRD --source "ABISS final benchmark run on BIRD dev, 11 Nov 2026" --write

# Domande predefinite delle tre schermate
npm run import:run -- --default-generate <id> --default-benchmark <id> --default-modes <id> --write
```

- `--collection` è il nome che compare nella GUI (`BIRD`, `Spider`).
- `--upload`: la collezione è stata caricata al booth (lo usa il gateway per le collezioni di più database): sostituisce
  solo le domande dei database del run, compare con stato `upload` e ha un database per ogni `db_ids` del run, anche
  senza domande (0 scritte, 0 accettate).
- `--source` è il testo mostrato come fonte. **È visibile al pubblico**: niente sigle interne o percorsi del server.
  L'import si ferma se ne trova.
- Ogni ingresso è facoltativo: cambia solo la parte richiesta. Rilanciare lo stesso comando dà lo stesso risultato.
- L'import **ricalcola** l'esito di ogni domanda e la decisione di ogni stage, e si ferma se non coincidono con
  quelli scritti nel run. Controlla anche che gli hash dei database siano quelli del manifest del run.
- Se l'import si ferma, il messaggio dice file, domanda e campo. Si corregge l'import con un test su quel caso,
  **non i dati**.

### L'import del benchmark

Legge il formato del benchmark finale (documento dei formati dentro l'archivio dell'11 nov 2026). Un file del formato
precedente viene rifiutato.

- **Controlla ciò che legge**: ricalcola l'etichetta di ogni turno dai voti del council, verifica che l'esito di EX
  corrisponda al motivo registrato, ricalcola l'esito del feedback dai voti dei valutatori. Se qualcosa non torna si
  ferma e dice file, conversazione e turno.
- **Una cartella con più collezioni**: tiene i file le cui domande sono nella collezione chiesta e elenca gli altri
  ("left out"). Si ferma se nessun file riguarda la collezione.
- **Sostituisce** tutti i dialoghi che la collezione aveva. Se una domanda predefinita sparisce, l'import non scrive
  nulla finché non se ne indica un'altra (`--default-benchmark`, `--default-modes` nello stesso comando).
- **Altri sistemi in prova**: stesso comando sulla cartella che contiene tutti i file dei risultati. Un sistema che la
  demo non conosce viene aggiunto all'elenco con il nome scritto nel file.

Provato su conversazioni vere ritagliate dal run (`tests/fixtures/bench_real/`) e su un esempio costruito a mano per
i casi che lì mancano (`tests/fixtures/bench_cut/`). Sui 12 file veri tutti i controlli passano.

Il pacchetto del run di BIRD è `../risposte giovanni/V2/mail 2/abiss_r5_bird_dev_2026-11-09_full.tar.xz`. Per rifare
l'import della generazione va prima estratto in una cartella temporanea (`tar -xJf <file> -C <cartella>`, circa 260 MB);
`--generation` vuole la cartella `abiss_r5_bird_dev_2026-11-09` che c'è dentro.

I database di BIRD non stanno in questa cartella (1,4 GB). Sulla macchina di Luca sono in
`~/abiss-datasets/bird_dev/dev_20240627/dev_databases`.

### Altri comandi

```bash
# Testi dell'Overview: formati accettati in ingresso e frase sull'origine della tassonomia, con la loro fonte
npm run set:overview -- --formats ".sqlite,.db,.sql,.csv,.xlsx,.zip" --formats-source "<chi li ha confermati, quando>" --write
npm run set:overview -- --taxonomy-origin "<testo>" --taxonomy-source "<da dove viene>" --write
# Four Modes: che cosa dice un mode che il sistema vede ("System sees: …" in cima alla colonna)
npm run set:overview -- --mode-sees "predicted=its own guess of the subcategory" --write

# Ritaglia poche domande vere da un run, per i test (tests/fixtures/run_cut/)
npm run cut:fixture -- <pacchetto del run> <cartella di uscita> <chiave della domanda>... [--max-answer 300]

# Ritaglia le conversazioni di poche domande da un file di risultati del benchmark (tests/fixtures/bench_real/)
npm run cut:bench -- <cartella dei risultati> <cartella di uscita> <nome del file dei risultati> <chiave della domanda>...

# Rigenera tests/fixtures/dialogues_cut.json, i dialoghi usati dai test delle schermate (dopo una modifica all'import)
npm run fixture:dialogues
```

`import:schemas`, `import:traces` e `swap` sono gli script della versione 1 (dati di aprile). La versione 2 non li
usa; restano per i loro test.

## Usarla in locale con i propri dataset

Chi scarica la demo può caricare un proprio dataset di molti database (un sottoinsieme di BIRD o di Spider, così come
le loro release lo impaginano, o una cartella per database): gateway in modalità operatore e upload più grandi,

```bash
cd ~/abiss-live/gateway
uv run python -m abiss_gateway --port 8765 --operator --max-upload-mb 2000
# poi http://127.0.0.1:8765/?operator=1 (la pagina chiede il token che il gateway stampa all'avvio)
```

L'operatore non ha limite di database per upload né di candidati per job; `--max-upload-mb` alza dimensione, byte e tempo
della conversione. Comandi, tabella dei limiti ed esempio BIRD/Spider: `gateway/README.md`, "Run it locally with your
own datasets". Il download della collezione gira con ABISS così com'è (il suo README dà i comandi con `--db_ids`).

## Al booth: copia fuori da iCloud

Questa cartella è dentro iCloud, che può togliere i file dal disco quando non servono ("file evicted").
Se `npm run lint` o `npm run dev` restano fermi senza usare CPU, la causa è questa, non il codice.

iCloud può anche creare copie "nome 2.ts" di file appena scritti e riportare un file a una versione precedente
(successo l'11 nov). Dopo aver creato file nuovi: `find . -name "* 2.*" -not -path "./node_modules/*"`.

Al booth si usa una copia della build **fuori da iCloud**:

```bash
npm run build
rsync -a --delete dist/ ~/abiss-booth/dist/
python3 -m http.server 4173 --directory ~/abiss-booth/dist     # poi http://localhost:4173
```

Basta un server di file qualsiasi: non serve `node_modules`. Provato il 10 nov 2026 con le richieste fuori da
`localhost` bloccate: le cinque schermate si aprono dentro e fuori da Presentation, nessun errore, e "Reset demo"
riporta alla domanda predefinita. Con il benchmark dell'11 nov la build pesa 211 MB.

## Screenshot e figure: da rifare

`npm run shots` e `npm run shots:paper` sono quelli della versione 1 e **oggi non funzionano**: cercano schermate
che non esistono più. Vanno riscritti per la versione 2 (vedi `../TODO.md`). La cartella `shots/` contiene ancora
le immagini della versione 1.

## Parole che non devono comparire

I nomi di lavoro del gruppo (sigle dei run, nomi dei server, percorsi) non devono comparire in nessun testo visibile.
Lo controlla `src/names.test.ts`: nessuna di quelle parole nei sorgenti della GUI e nei testi "fonte" dei dati,
nessun percorso del server in nessun file di `demo_data/`. L'elenco è in `scripts/lib/run/names.ts`.

Le sezioni del JSON che vengono dalla versione 1 (`examples`, `scenario1_generation_traces`, `scenario2_branches`,
`scenario3_mode_comparisons`) non sono lette da nessuna schermata e sono fuori da questo controllo.

## Struttura

```
src/data/        schema (zod) del JSON principale e dei file di dettaglio, caricamento, selezione delle domande,
                 regole di voto, vista degli stage, vista dei dialoghi
src/replay/      motore del replay (riduttore puro + hook)
src/present/     tasti della modalità Presentation
src/state/       stato globale (zustand), flag dell'URL, selezione condivisa tra le schermate
src/screens/     Overview, GenerateValidate, Benchmarking, FourModes, PaperResults
src/components/  frase di configurazione, card delle domande, linea degli stage, chat, pannello dell'utente simulato,
                 pannello del database, barra in basso
src/live/        contratto del futuro pulsante Live (CONTRACT.md e i due adapter): non usato da questa build
scripts/         import_run, set_overview, cut_run_fixture, cut_bench_fixture, build_dialogues_fixture (+ lib/run con i test);
                 script della versione 1
plugins/         plugin Vite che serve e copia i dati da ../demo_data
tests/fixtures/  domande e conversazioni vere ritagliate dal run, esempio di benchmark costruito a mano, database minimo,
                 JSON di aprile congelato
```
