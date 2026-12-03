BEGIN TRANSACTION;
CREATE TABLE stations (
    station_id   INTEGER PRIMARY KEY,
    name         TEXT    NOT NULL,
    city         TEXT    NOT NULL,
    address      TEXT    NOT NULL,
    latitude     REAL    NOT NULL,
    longitude    REAL    NOT NULL,
    capacity     INTEGER NOT NULL,
    opened_date  TEXT    NOT NULL,
    status       TEXT    NOT NULL
);
INSERT INTO "stations" VALUES(1,'Politeama','Palermo','Piazza Ruggero Settimo 1',38.1245,13.3557,12,'2025-01-10','active');
INSERT INTO "stations" VALUES(2,'Teatro Massimo','Palermo','Piazza Giuseppe Verdi 2',38.1203,13.357,24,'2025-01-10','active');
INSERT INTO "stations" VALUES(3,'Quattro Canti','Palermo','Via Maqueda 180',38.1157,13.3616,12,'2025-01-10','active');
INSERT INTO "stations" VALUES(4,'Stazione Centrale','Palermo','Piazza Giulio Cesare 5',38.1094,13.3664,10,'2025-01-10','active');
INSERT INTO "stations" VALUES(5,'Foro Italico','Palermo','Via Foro Umberto I 20',38.117,13.372,20,'2025-01-20','active');
INSERT INTO "stations" VALUES(6,'La Cala','Palermo','Via Cala 14',38.119,13.368,20,'2025-01-20','active');
INSERT INTO "stations" VALUES(7,'Libertà','Palermo','Via della Libertà 60',38.131,13.35,15,'2025-01-20','active');
INSERT INTO "stations" VALUES(8,'Giardino Inglese','Palermo','Via della Libertà 130',38.134,13.348,20,'2025-02-01','active');
INSERT INTO "stations" VALUES(9,'Università','Palermo','Viale delle Scienze 9',38.104,13.348,15,'2025-02-01','active');
INSERT INTO "stations" VALUES(10,'Mondello','Palermo','Viale Regina Elena 41',38.196,13.329,20,'2025-05-15','active');
INSERT INTO "stations" VALUES(11,'Notarbartolo','Palermo','Via Emanuele Notarbartolo 30',38.133,13.342,15,'2025-02-15','active');
INSERT INTO "stations" VALUES(12,'Zisa','Palermo','Piazza Zisa 3',38.117,13.343,18,'2025-02-15','closed');
INSERT INTO "stations" VALUES(13,'Piazza Duomo','Catania','Piazza del Duomo 1',37.5025,15.0874,18,'2025-01-15','active');
INSERT INTO "stations" VALUES(14,'Stesicoro','Catania','Piazza Stesicoro 10',37.5077,15.0861,12,'2025-01-15','active');
INSERT INTO "stations" VALUES(15,'Villa Bellini','Catania','Via Etnea 300',37.511,15.085,20,'2025-01-15','active');
INSERT INTO "stations" VALUES(16,'Stazione Catania','Catania','Piazza Papa Giovanni XXIII 1',37.5065,15.099,18,'2025-01-15','active');
INSERT INTO "stations" VALUES(17,'Piazza Europa','Catania','Viale Ruggero di Lauria 2',37.518,15.104,12,'2025-02-01','active');
INSERT INTO "stations" VALUES(18,'Cittadella','Catania','Via Santa Sofia 64',37.527,15.073,18,'2025-02-01','active');
INSERT INTO "stations" VALUES(19,'Corso Italia','Catania','Corso Italia 120',37.515,15.098,18,'2025-02-01','maintenance');
INSERT INTO "stations" VALUES(20,'Teatro Bellini','Catania','Piazza Vincenzo Bellini 4',37.5035,15.092,20,'2025-02-10','active');
INSERT INTO "stations" VALUES(21,'Piazza Cavour','Catania','Piazza Cavour 7',37.519,15.083,30,'2025-02-10','active');
INSERT INTO "stations" VALUES(22,'Piazza Cairoli','Messina','Piazza Cairoli 1',38.19,15.553,15,'2025-02-01','active');
INSERT INTO "stations" VALUES(23,'Stazione Marittima','Messina','Via Vittorio Emanuele II 12',38.188,15.561,15,'2025-02-01','active');
INSERT INTO "stations" VALUES(24,'Piazza Duomo','Messina','Piazza del Duomo 5',38.1925,15.5545,20,'2025-02-01','active');
INSERT INTO "stations" VALUES(25,'Annunziata','Messina','Viale Annunziata 50',38.215,15.56,20,'2025-03-01','active');
INSERT INTO "stations" VALUES(26,'Torre Faro','Messina','Via Lanterna 3',38.265,15.643,15,'2025-06-01','maintenance');
INSERT INTO "stations" VALUES(27,'Ortigia','Siracusa','Largo XXV Luglio 1',37.064,15.293,20,'2025-03-01','active');
INSERT INTO "stations" VALUES(28,'Fonte Aretusa','Siracusa','Lungomare Alfeo 2',37.059,15.292,24,'2025-03-01','active');
INSERT INTO "stations" VALUES(29,'Stazione Siracusa','Siracusa','Via Francesco Crispi 1',37.07,15.28,20,'2025-03-01','active');
INSERT INTO "stations" VALUES(30,'Neapolis','Siracusa','Viale Paradiso 14',37.076,15.274,15,'2025-03-15','active');
CREATE TABLE members (
    member_id       INTEGER PRIMARY KEY,
    first_name      TEXT    NOT NULL,
    last_name       TEXT    NOT NULL,
    birth_year      INTEGER NOT NULL,
    city            TEXT    NOT NULL,
    plan            TEXT    NOT NULL,
    membership_fee  REAL    NOT NULL,
    join_date       TEXT    NOT NULL,
    status          TEXT    NOT NULL
);
INSERT INTO "members" VALUES(1,'Antonino','Lo Cascio',1987,'Palermo','annual',79.0,'2025-06-25','active');
INSERT INTO "members" VALUES(2,'Antonino','Costa',1970,'Messina','pay_per_ride',0.0,'2025-09-15','active');
INSERT INTO "members" VALUES(3,'Francesco','Messina',2006,'Catania','monthly',6.9,'2025-04-15','active');
INSERT INTO "members" VALUES(4,'Maria','Marino',1999,'Catania','annual',79.0,'2025-09-29','active');
INSERT INTO "members" VALUES(5,'Chiara','Gallo',1971,'Palermo','pay_per_ride',0.0,'2025-03-02','active');
INSERT INTO "members" VALUES(6,'Giuseppe','Gallo',1965,'Catania','pay_per_ride',0.0,'2025-01-22','active');
INSERT INTO "members" VALUES(7,'Maria','Leone',1979,'Catania','monthly',9.9,'2025-09-28','active');
INSERT INTO "members" VALUES(8,'Davide','Marino',1971,'Messina','monthly',9.9,'2025-04-20','suspended');
INSERT INTO "members" VALUES(9,'Federica','Di Stefano',1996,'Palermo','annual',79.0,'2025-05-28','cancelled');
INSERT INTO "members" VALUES(10,'Francesco','Caruso',1993,'Palermo','monthly',9.9,'2025-05-13','active');
INSERT INTO "members" VALUES(11,'Giovanni','Costa',1989,'Catania','monthly',9.9,'2025-08-30','active');
INSERT INTO "members" VALUES(12,'Chiara','Parisi',2003,'Catania','pay_per_ride',0.0,'2025-07-16','active');
INSERT INTO "members" VALUES(13,'Gaetano','Bruno',1984,'Messina','monthly',9.9,'2025-01-28','active');
INSERT INTO "members" VALUES(14,'Chiara','Caruso',1999,'Messina','pay_per_ride',0.0,'2025-04-12','active');
INSERT INTO "members" VALUES(15,'Davide','Mancuso',1971,'Palermo','annual',79.0,'2025-04-24','active');
INSERT INTO "members" VALUES(16,'Davide','Vitale',1976,'Messina','pay_per_ride',0.0,'2025-03-08','active');
INSERT INTO "members" VALUES(17,'Federica','Di Stefano',1963,'Palermo','pay_per_ride',0.0,'2025-03-27','active');
INSERT INTO "members" VALUES(18,'Francesco','Romano',1971,'Palermo','annual',79.0,'2025-08-07','active');
INSERT INTO "members" VALUES(19,'Giulia','Di Stefano',1984,'Palermo','pay_per_ride',0.0,'2025-04-26','cancelled');
INSERT INTO "members" VALUES(20,'Vincenzo','Calabrese',1978,'Catania','pay_per_ride',0.0,'2025-04-12','active');
INSERT INTO "members" VALUES(21,'Chiara','Leone',1984,'Palermo','annual',79.0,'2025-02-08','active');
INSERT INTO "members" VALUES(22,'Gaetano','Rizzo',2003,'Catania','pay_per_ride',0.0,'2025-06-10','active');
INSERT INTO "members" VALUES(23,'Chiara','Bruno',2003,'Palermo','pay_per_ride',0.0,'2025-03-07','active');
INSERT INTO "members" VALUES(24,'Roberta','Parisi',2003,'Catania','monthly',6.9,'2025-08-01','active');
INSERT INTO "members" VALUES(25,'Marco','Leone',1998,'Catania','pay_per_ride',0.0,'2025-09-04','cancelled');
INSERT INTO "members" VALUES(26,'Chiara','Gallo',1988,'Palermo','annual',79.0,'2025-05-03','active');
INSERT INTO "members" VALUES(27,'Chiara','Mancuso',1976,'Siracusa','annual',79.0,'2025-05-10','cancelled');
INSERT INTO "members" VALUES(28,'Chiara','Caruso',1987,'Messina','annual',79.0,'2025-07-31','active');
INSERT INTO "members" VALUES(29,'Sara','La Rosa',1986,'Messina','annual',79.0,'2025-04-24','suspended');
INSERT INTO "members" VALUES(30,'Giovanni','Calabrese',1994,'Catania','pay_per_ride',0.0,'2025-05-25','active');
INSERT INTO "members" VALUES(31,'Marco','Bruno',1996,'Palermo','monthly',9.9,'2025-09-13','active');
INSERT INTO "members" VALUES(32,'Ilaria','La Rosa',2000,'Catania','annual',49.0,'2025-02-13','active');
INSERT INTO "members" VALUES(33,'Giorgia','Bruno',2002,'Catania','annual',49.0,'2025-03-04','active');
INSERT INTO "members" VALUES(34,'Luca','Puglisi',1974,'Catania','monthly',9.9,'2025-07-21','active');
INSERT INTO "members" VALUES(35,'Valentina','Leone',1999,'Siracusa','pay_per_ride',0.0,'2025-06-16','active');
INSERT INTO "members" VALUES(36,'Gaetano','Lombardo',1981,'Palermo','pay_per_ride',0.0,'2025-09-06','active');
INSERT INTO "members" VALUES(37,'Martina','Leone',1979,'Siracusa','pay_per_ride',0.0,'2025-09-28','active');
INSERT INTO "members" VALUES(38,'Vincenzo','Di Stefano',1998,'Catania','monthly',9.9,'2025-06-04','active');
INSERT INTO "members" VALUES(39,'Gaetano','Messina',1965,'Catania','pay_per_ride',0.0,'2025-03-19','active');
INSERT INTO "members" VALUES(40,'Giuseppe','Barbera',2000,'Catania','monthly',6.9,'2025-09-19','cancelled');
INSERT INTO "members" VALUES(41,'Elisa','Barbera',1962,'Catania','pay_per_ride',0.0,'2025-06-03','active');
INSERT INTO "members" VALUES(42,'Roberta','Vitale',1977,'Palermo','monthly',9.9,'2025-07-21','active');
INSERT INTO "members" VALUES(43,'Salvatore','Barbera',1980,'Palermo','annual',79.0,'2025-08-03','active');
INSERT INTO "members" VALUES(44,'Chiara','Sorrentino',1966,'Siracusa','monthly',9.9,'2025-03-02','cancelled');
INSERT INTO "members" VALUES(45,'Giuseppe','Greco',1958,'Messina','monthly',9.9,'2025-08-26','active');
INSERT INTO "members" VALUES(46,'Maria','Mancuso',2000,'Palermo','monthly',6.9,'2025-04-15','active');
INSERT INTO "members" VALUES(47,'Giuseppe','Ferrara',1998,'Palermo','monthly',9.9,'2025-03-07','active');
INSERT INTO "members" VALUES(48,'Mario','Spinella',1990,'Siracusa','pay_per_ride',0.0,'2025-09-20','active');
INSERT INTO "members" VALUES(49,'Giovanni','Barbera',2002,'Messina','annual',49.0,'2025-08-27','active');
INSERT INTO "members" VALUES(50,'Francesca','Romano',1988,'Siracusa','monthly',9.9,'2025-09-21','active');
INSERT INTO "members" VALUES(51,'Giulia','Leone',1985,'Catania','pay_per_ride',0.0,'2025-01-30','active');
INSERT INTO "members" VALUES(52,'Roberta','Pappalardo',2004,'Messina','monthly',6.9,'2025-04-23','cancelled');
INSERT INTO "members" VALUES(53,'Carmela','Russo',1983,'Palermo','monthly',9.9,'2025-07-27','active');
INSERT INTO "members" VALUES(54,'Alessia','Rizzo',1993,'Palermo','pay_per_ride',0.0,'2025-08-07','cancelled');
INSERT INTO "members" VALUES(55,'Maria','Ferrara',1973,'Catania','annual',79.0,'2025-09-15','active');
INSERT INTO "members" VALUES(56,'Roberta','Di Stefano',1964,'Catania','monthly',9.9,'2025-01-22','active');
INSERT INTO "members" VALUES(57,'Ilaria','Di Stefano',1996,'Palermo','pay_per_ride',0.0,'2025-01-17','cancelled');
INSERT INTO "members" VALUES(58,'Carmela','Puglisi',1962,'Catania','annual',79.0,'2025-06-10','active');
INSERT INTO "members" VALUES(59,'Alessandro','Romano',1967,'Messina','annual',79.0,'2025-04-02','active');
INSERT INTO "members" VALUES(60,'Giuseppe','Barbera',1962,'Palermo','monthly',9.9,'2025-02-02','active');
INSERT INTO "members" VALUES(61,'Sara','Vitale',1985,'Catania','monthly',9.9,'2025-06-09','active');
INSERT INTO "members" VALUES(62,'Sara','Puglisi',1996,'Palermo','annual',79.0,'2025-08-21','cancelled');
INSERT INTO "members" VALUES(63,'Sara','Mancuso',1991,'Palermo','pay_per_ride',0.0,'2025-09-22','active');
INSERT INTO "members" VALUES(64,'Giovanni','Bruno',1986,'Palermo','monthly',9.9,'2025-04-14','active');
INSERT INTO "members" VALUES(65,'Antonino','Lombardo',1995,'Palermo','monthly',9.9,'2025-06-18','active');
INSERT INTO "members" VALUES(66,'Antonino','Lombardo',1967,'Messina','monthly',9.9,'2025-05-20','active');
INSERT INTO "members" VALUES(67,'Paolo','Caruso',1987,'Palermo','annual',79.0,'2025-03-27','active');
INSERT INTO "members" VALUES(68,'Paolo','Lombardo',1972,'Palermo','monthly',9.9,'2025-07-18','active');
INSERT INTO "members" VALUES(69,'Alessia','Leone',1976,'Palermo','annual',79.0,'2025-09-17','active');
INSERT INTO "members" VALUES(70,'Chiara','Barbera',1995,'Palermo','pay_per_ride',0.0,'2025-08-10','active');
INSERT INTO "members" VALUES(71,'Marco','Parisi',1968,'Palermo','pay_per_ride',0.0,'2025-08-03','active');
INSERT INTO "members" VALUES(72,'Carmela','Russo',1995,'Messina','monthly',9.9,'2025-08-04','active');
INSERT INTO "members" VALUES(73,'Rosario','Cusumano',1978,'Palermo','pay_per_ride',0.0,'2025-04-25','cancelled');
INSERT INTO "members" VALUES(74,'Carmela','Pappalardo',1995,'Palermo','monthly',9.9,'2025-02-01','active');
INSERT INTO "members" VALUES(75,'Giulia','Messina',2000,'Palermo','pay_per_ride',0.0,'2025-03-10','active');
INSERT INTO "members" VALUES(76,'Roberta','Catalano',1980,'Catania','annual',79.0,'2025-06-28','suspended');
INSERT INTO "members" VALUES(77,'Sara','Costa',2000,'Siracusa','annual',49.0,'2025-07-01','suspended');
INSERT INTO "members" VALUES(78,'Andrea','Gallo',1984,'Palermo','pay_per_ride',0.0,'2025-02-13','active');
INSERT INTO "members" VALUES(79,'Elisa','Mancuso',1984,'Catania','pay_per_ride',0.0,'2025-05-10','active');
INSERT INTO "members" VALUES(80,'Salvatore','Rizzo',1979,'Palermo','pay_per_ride',0.0,'2025-04-24','active');
CREATE TABLE bikes (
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
);
INSERT INTO "bikes" VALUES(1,'BK-1001','electric','E-City 500',500,11,'2025-02-09',1833.66,'available');
INSERT INTO "bikes" VALUES(2,'BK-1002','classic','Urbano 3V',NULL,17,'2025-01-31',481.34,'maintenance');
INSERT INTO "bikes" VALUES(3,'BK-1003','classic','Urbano 3V',NULL,15,'2025-01-10',468.53,'available');
INSERT INTO "bikes" VALUES(4,'BK-1004','classic','Urbano 7V',NULL,4,'2025-01-03',576.38,'maintenance');
INSERT INTO "bikes" VALUES(5,'BK-1005','classic','Urbano 3V',NULL,4,'2025-01-05',477.58,'available');
INSERT INTO "bikes" VALUES(6,'BK-1006','classic','Urbano 3V',NULL,20,'2025-02-06',474.58,'available');
INSERT INTO "bikes" VALUES(7,'BK-1007','classic','Urbano 3V',NULL,5,'2025-01-19',459.8,'available');
INSERT INTO "bikes" VALUES(8,'BK-1008','electric','E-City 500',500,9,'2025-02-01',1737.6,'available');
INSERT INTO "bikes" VALUES(9,'BK-1009','classic','Urbano 3V',NULL,14,'2025-01-05',498.64,'available');
INSERT INTO "bikes" VALUES(10,'BK-1010','electric','E-Trek 625',625,14,'2025-01-06',2327.98,'available');
INSERT INTO "bikes" VALUES(11,'BK-1011','electric','E-City 500',500,15,'2025-01-09',1834.67,'maintenance');
INSERT INTO "bikes" VALUES(12,'BK-1012','classic','Urbano 7V',NULL,11,'2025-02-12',606.35,'available');
INSERT INTO "bikes" VALUES(13,'BK-1013','electric','E-Trek 625',625,8,'2025-01-24',2492.39,'available');
INSERT INTO "bikes" VALUES(14,'BK-1014','electric','E-Trek 625',625,1,'2025-01-02',2399.53,'available');
INSERT INTO "bikes" VALUES(15,'BK-1015','electric','E-Trek 625',625,27,'2025-02-27',2372.47,'available');
INSERT INTO "bikes" VALUES(16,'BK-1016','classic','Urbano 7V',NULL,1,'2025-01-10',576.32,'available');
INSERT INTO "bikes" VALUES(17,'BK-1017','classic','Urbano 7V',NULL,6,'2025-01-16',576.36,'available');
INSERT INTO "bikes" VALUES(18,'BK-1018','classic','Urbano 3V',NULL,15,'2025-01-08',496.64,'in_use');
INSERT INTO "bikes" VALUES(19,'BK-1019','classic','Urbano 3V',NULL,27,'2025-02-22',490.39,'available');
INSERT INTO "bikes" VALUES(20,'BK-1020','classic','Urbano 7V',NULL,7,'2025-01-13',599.68,'available');
INSERT INTO "bikes" VALUES(21,'BK-1021','electric','E-Trek 625',625,1,'2025-01-03',2418.35,'available');
INSERT INTO "bikes" VALUES(22,'BK-1022','electric','E-City 500',500,18,'2025-01-22',1739.69,'available');
INSERT INTO "bikes" VALUES(23,'BK-1023','classic','Urbano 3V',NULL,13,'2025-01-12',476.54,'available');
INSERT INTO "bikes" VALUES(24,'BK-1024','electric','E-City 400',400,24,'2025-01-24',1498.77,'available');
INSERT INTO "bikes" VALUES(25,'BK-1025','classic','Urbano 7V',NULL,7,'2025-01-16',576.03,'available');
INSERT INTO "bikes" VALUES(26,'BK-1026','classic','Urbano 7V',NULL,30,'2025-03-08',588.33,'available');
INSERT INTO "bikes" VALUES(27,'BK-1027','electric','E-City 500',500,17,'2025-01-24',1780.79,'maintenance');
INSERT INTO "bikes" VALUES(28,'BK-1028','classic','Urbano 7V',NULL,18,'2025-01-23',580.67,'retired');
INSERT INTO "bikes" VALUES(29,'BK-1029','electric','E-City 500',500,8,'2025-01-27',1718.11,'available');
INSERT INTO "bikes" VALUES(30,'BK-1030','classic','Urbano 7V',NULL,6,'2025-01-14',577.44,'available');
INSERT INTO "bikes" VALUES(31,'BK-1031','electric','E-Trek 625',625,27,'2025-02-27',2507.98,'in_use');
INSERT INTO "bikes" VALUES(32,'BK-1032','electric','E-City 400',400,2,'2025-01-09',1399.97,'available');
INSERT INTO "bikes" VALUES(33,'BK-1033','classic','Urbano 3V',NULL,3,'2025-01-02',474.35,'available');
INSERT INTO "bikes" VALUES(34,'BK-1034','classic','Urbano 7V',NULL,16,'2025-01-11',586.66,'available');
INSERT INTO "bikes" VALUES(35,'BK-1035','classic','Urbano 7V',NULL,1,'2025-01-02',582.43,'available');
INSERT INTO "bikes" VALUES(36,'BK-1036','electric','E-Trek 625',625,7,'2025-01-13',2390.27,'available');
INSERT INTO "bikes" VALUES(37,'BK-1037','classic','Urbano 3V',NULL,1,'2025-01-07',469.55,'available');
INSERT INTO "bikes" VALUES(38,'BK-1038','electric','E-City 500',500,18,'2025-01-23',1790.33,'available');
INSERT INTO "bikes" VALUES(39,'BK-1039','electric','E-City 400',400,2,'2025-01-10',1426.84,'available');
INSERT INTO "bikes" VALUES(40,'BK-1040','electric','E-City 500',500,22,'2025-01-24',1802.18,'available');
INSERT INTO "bikes" VALUES(41,'BK-1041','electric','E-City 500',500,22,'2025-01-27',1822.16,'available');
INSERT INTO "bikes" VALUES(42,'BK-1042','classic','Urbano 7V',NULL,3,'2025-01-08',572.8,'available');
INSERT INTO "bikes" VALUES(43,'BK-1043','classic','Urbano 3V',NULL,20,'2025-02-04',464.88,'maintenance');
INSERT INTO "bikes" VALUES(44,'BK-1044','electric','E-City 500',500,2,'2025-01-07',1813.79,'in_use');
INSERT INTO "bikes" VALUES(45,'BK-1045','classic','Urbano 3V',NULL,27,'2025-02-22',456.43,'available');
INSERT INTO "bikes" VALUES(46,'BK-1046','classic','Urbano 3V',NULL,17,'2025-01-28',500.26,'available');
INSERT INTO "bikes" VALUES(47,'BK-1047','electric','E-City 400',400,2,'2025-01-05',1461.48,'available');
INSERT INTO "bikes" VALUES(48,'BK-1048','classic','Urbano 7V',NULL,22,'2025-01-22',582.44,'available');
INSERT INTO "bikes" VALUES(49,'BK-1049','classic','Urbano 7V',NULL,22,'2025-01-29',617.81,'available');
INSERT INTO "bikes" VALUES(50,'BK-1050','electric','E-Trek 625',625,9,'2025-01-26',2404.25,'retired');
INSERT INTO "bikes" VALUES(51,'BK-1051','classic','Urbano 7V',NULL,26,'2025-05-24',613.92,'available');
INSERT INTO "bikes" VALUES(52,'BK-1052','electric','E-City 400',400,2,'2025-01-05',1384.51,'available');
INSERT INTO "bikes" VALUES(53,'BK-1053','classic','Urbano 3V',NULL,18,'2025-01-26',486.27,'available');
INSERT INTO "bikes" VALUES(54,'BK-1054','electric','E-City 400',400,7,'2025-01-14',1446.32,'available');
INSERT INTO "bikes" VALUES(55,'BK-1055','classic','Urbano 7V',NULL,16,'2025-01-10',592.41,'available');
INSERT INTO "bikes" VALUES(56,'BK-1056','classic','Urbano 7V',NULL,2,'2025-01-03',590.21,'available');
INSERT INTO "bikes" VALUES(57,'BK-1057','classic','Urbano 7V',NULL,6,'2025-01-13',581.79,'available');
INSERT INTO "bikes" VALUES(58,'BK-1058','classic','Urbano 7V',NULL,26,'2025-05-31',575.81,'in_use');
INSERT INTO "bikes" VALUES(59,'BK-1059','classic','Urbano 7V',NULL,4,'2025-01-05',585.81,'retired');
INSERT INTO "bikes" VALUES(60,'BK-1060','electric','E-Trek 625',625,4,'2025-01-07',2312.8,'in_use');
CREATE TABLE trips (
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
);
INSERT INTO "trips" VALUES(1,35,74,2,4,'2025-03-01 19:48:46','2025-03-01 19:57:13',8,1.81,0.0);
INSERT INTO "trips" VALUES(2,55,33,18,20,'2025-03-05 17:41:26','2025-03-05 18:46:20',64,4.06,1.0);
INSERT INTO "trips" VALUES(3,19,44,29,27,'2025-03-20 07:09:34','2025-03-20 07:17:38',8,2.0,0.0);
INSERT INTO "trips" VALUES(4,19,16,27,29,'2025-03-20 08:49:29','2025-03-20 08:58:37',9,2.01,2.8);
INSERT INTO "trips" VALUES(5,11,32,18,15,'2025-03-21 20:38:11','2025-03-21 20:46:36',8,2.62,0.8);
INSERT INTO "trips" VALUES(6,34,32,18,13,'2025-03-24 10:59:20','2025-03-24 11:14:33',15,3.87,0.0);
INSERT INTO "trips" VALUES(7,10,67,14,19,'2025-03-28 09:40:37','2025-03-28 09:47:07',6,1.87,0.6);
INSERT INTO "trips" VALUES(8,1,21,3,6,'2025-04-01 18:32:09','2025-04-01 18:35:45',3,1.04,0.3);
INSERT INTO "trips" VALUES(9,41,59,23,22,'2025-04-03 11:18:06','2025-04-03 11:22:14',4,0.93,0.4);
INSERT INTO "trips" VALUES(10,46,39,16,15,'2025-04-06 10:21:18','2025-04-06 10:30:23',9,1.65,2.8);
INSERT INTO "trips" VALUES(11,28,39,13,14,'2025-04-09 15:17:59','2025-04-09 15:51:18',33,0.76,7.6);
INSERT INTO "trips" VALUES(12,20,78,9,12,'2025-04-14 09:01:35','2025-04-14 09:12:48',11,2.38,3.2);
INSERT INTO "trips" VALUES(13,26,20,27,29,'2025-04-14 19:08:58','2025-04-14 19:17:10',8,1.96,2.6);
INSERT INTO "trips" VALUES(14,38,51,21,13,'2025-04-17 22:15:11','2025-04-17 22:26:44',11,2.82,4.85);
INSERT INTO "trips" VALUES(15,52,64,3,3,'2025-04-19 08:14:26','2025-04-19 08:41:33',27,8.89,2.7);
INSERT INTO "trips" VALUES(16,31,44,29,27,'2025-04-22 21:03:33','2025-04-22 21:09:53',6,1.89,0.6);
INSERT INTO "trips" VALUES(17,7,17,9,4,'2025-04-27 08:58:39','2025-04-27 09:11:35',12,2.09,3.4);
INSERT INTO "trips" VALUES(18,36,14,8,3,'2025-04-28 10:24:58','2025-04-28 11:26:46',61,3.72,22.35);
INSERT INTO "trips" VALUES(19,42,15,4,2,'2025-04-30 11:14:49','2025-04-30 11:25:11',10,2.22,0.0);
INSERT INTO "trips" VALUES(20,21,47,6,11,'2025-05-04 16:34:09','2025-05-04 16:50:34',16,3.98,1.6);
INSERT INTO "trips" VALUES(21,2,32,20,16,'2025-05-04 16:47:39','2025-05-04 16:54:14',6,0.98,0.0);
INSERT INTO "trips" VALUES(22,39,23,2,3,'2025-05-05 17:52:14','2025-05-05 17:56:12',3,0.87,2.05);
INSERT INTO "trips" VALUES(23,49,14,22,24,'2025-05-06 08:07:22','2025-05-06 09:01:24',54,0.44,11.8);
INSERT INTO "trips" VALUES(24,13,5,9,8,'2025-05-10 08:16:17','2025-05-10 08:33:06',16,4.12,6.6);
INSERT INTO "trips" VALUES(25,5,5,1,11,'2025-05-10 18:57:19','2025-05-10 19:06:06',8,2.01,2.6);
INSERT INTO "trips" VALUES(26,24,52,24,24,'2025-05-12 18:17:54','2025-05-12 19:48:43',90,8.29,10.0);
INSERT INTO "trips" VALUES(27,54,75,11,3,'2025-05-12 18:55:14','2025-05-12 19:35:01',39,3.23,14.65);
INSERT INTO "trips" VALUES(28,25,19,2,4,'2025-05-13 16:45:25','2025-05-13 16:57:53',12,2.13,3.4);
INSERT INTO "trips" VALUES(29,52,19,1,3,'2025-05-13 20:37:13','2025-05-13 20:42:39',5,1.44,2.75);
INSERT INTO "trips" VALUES(30,24,14,24,22,'2025-05-13 21:43:47','2025-05-13 21:46:27',2,0.41,1.7);
INSERT INTO "trips" VALUES(31,49,23,25,22,'2025-05-15 20:55:30','2025-05-15 21:16:16',20,4.28,5.0);
INSERT INTO "trips" VALUES(32,40,59,24,22,'2025-05-18 19:05:31','2025-05-18 19:07:45',2,0.4,0.2);
INSERT INTO "trips" VALUES(33,10,32,13,21,'2025-05-20 18:06:42','2025-05-20 18:41:51',35,2.33,4.0);
INSERT INTO "trips" VALUES(34,40,46,23,22,'2025-05-21 11:09:08','2025-05-21 11:12:51',3,1.07,0.3);
INSERT INTO "trips" VALUES(35,8,15,10,5,'2025-05-23 22:00:40','2025-05-23 22:47:30',46,11.64,5.1);
INSERT INTO "trips" VALUES(36,23,20,16,14,'2025-05-24 08:58:25','2025-05-24 09:05:12',6,1.44,2.2);
INSERT INTO "trips" VALUES(37,1,10,8,12,'2025-05-24 17:34:48','2025-05-24 17:45:17',10,3.0,1.0);
INSERT INTO "trips" VALUES(38,40,8,22,25,'2025-05-26 10:07:17','2025-05-26 10:23:17',16,3.77,1.6);
INSERT INTO "trips" VALUES(39,22,39,14,16,'2025-05-27 19:39:29','2025-05-27 19:46:44',7,1.77,3.45);
INSERT INTO "trips" VALUES(40,23,6,14,16,'2025-05-28 17:15:43','2025-05-28 18:02:39',46,1.8,10.2);
INSERT INTO "trips" VALUES(41,20,75,2,9,'2025-06-01 11:02:30','2025-06-01 11:20:48',18,2.98,4.6);
INSERT INTO "trips" VALUES(42,6,39,13,21,'2025-06-04 14:53:17','2025-06-04 15:02:36',9,2.32,2.8);
INSERT INTO "trips" VALUES(43,24,59,22,26,'2025-06-05 19:38:30','2025-06-05 20:29:52',51,16.23,5.6);
INSERT INTO "trips" VALUES(44,5,23,2,10,'2025-06-13 16:17:13','2025-06-13 17:30:51',73,12.75,15.6);
INSERT INTO "trips" VALUES(45,18,39,13,15,'2025-06-14 19:47:35','2025-06-14 20:35:16',47,1.4,10.4);
INSERT INTO "trips" VALUES(46,3,30,15,18,'2025-06-14 21:08:33','2025-06-14 21:23:50',15,2.98,4.0);
INSERT INTO "trips" VALUES(47,22,33,17,19,'2025-06-14 21:09:56','2025-06-14 21:14:19',4,0.84,0.4);
INSERT INTO "trips" VALUES(48,38,58,16,19,'2025-06-16 07:07:04','2025-06-16 07:12:37',5,1.29,0.5);
INSERT INTO "trips" VALUES(49,8,23,2,6,'2025-06-16 21:38:10','2025-06-16 22:09:19',31,1.52,11.85);
INSERT INTO "trips" VALUES(50,46,39,20,13,'2025-06-17 16:26:34','2025-06-17 16:29:06',2,0.53,1.4);
INSERT INTO "trips" VALUES(51,1,9,9,8,'2025-06-18 19:05:53','2025-06-18 19:28:34',22,4.92,2.2);
INSERT INTO "trips" VALUES(52,2,39,18,17,'2025-06-19 11:23:46','2025-06-19 11:52:51',29,4.4,6.8);
INSERT INTO "trips" VALUES(53,11,39,18,21,'2025-06-21 13:49:48','2025-06-21 13:56:47',6,1.93,3.1);
INSERT INTO "trips" VALUES(54,58,8,25,25,'2025-06-22 19:07:01','2025-06-22 19:17:11',10,2.7,0.0);
INSERT INTO "trips" VALUES(55,27,33,20,16,'2025-06-22 19:15:55','2025-06-22 19:18:56',3,1.07,0.3);
INSERT INTO "trips" VALUES(56,28,20,15,16,'2025-06-23 08:47:08','2025-06-23 08:55:12',8,1.78,2.6);
INSERT INTO "trips" VALUES(57,6,6,15,21,'2025-06-27 18:36:39','2025-06-27 18:43:45',7,1.42,2.4);
INSERT INTO "trips" VALUES(58,49,59,25,24,'2025-06-27 22:23:53','2025-06-27 23:36:34',72,3.07,1.0);
INSERT INTO "trips" VALUES(59,5,75,9,8,'2025-06-30 08:05:46','2025-06-30 08:30:20',24,4.7,5.8);
INSERT INTO "trips" VALUES(60,43,39,15,13,'2025-06-30 08:37:54','2025-06-30 08:46:51',8,1.28,2.6);
INSERT INTO "trips" VALUES(61,41,14,23,22,'2025-07-02 07:31:52','2025-07-02 07:37:24',5,1.09,2.75);
INSERT INTO "trips" VALUES(62,13,23,3,4,'2025-07-02 18:36:54','2025-07-02 18:42:25',5,1.3,2.75);
INSERT INTO "trips" VALUES(63,49,59,24,26,'2025-07-03 14:27:18','2025-07-03 15:32:54',65,14.22,1.0);
INSERT INTO "trips" VALUES(64,13,10,12,1,'2025-07-03 19:44:56','2025-07-03 19:51:27',6,1.81,0.6);
INSERT INTO "trips" VALUES(65,37,15,5,3,'2025-07-04 19:13:36','2025-07-04 19:18:36',5,1.29,0.0);
INSERT INTO "trips" VALUES(66,29,15,2,9,'2025-07-05 08:59:59','2025-07-05 09:09:55',9,2.76,0.9);
INSERT INTO "trips" VALUES(67,40,66,22,24,'2025-07-05 10:47:44','2025-07-05 10:50:36',2,0.42,0.2);
INSERT INTO "trips" VALUES(68,27,39,17,15,'2025-07-06 07:34:21','2025-07-06 07:43:19',8,2.69,3.8);
INSERT INTO "trips" VALUES(69,36,26,10,8,'2025-07-06 09:25:30','2025-07-06 09:57:03',31,9.36,3.6);
INSERT INTO "trips" VALUES(70,14,5,4,1,'2025-07-06 15:37:45','2025-07-06 15:47:24',9,2.9,4.15);
INSERT INTO "trips" VALUES(71,18,76,13,21,'2025-07-09 11:03:56','2025-07-09 11:16:24',12,2.47,0.0);
INSERT INTO "trips" VALUES(72,2,33,13,16,'2025-07-10 15:16:57','2025-07-10 15:24:04',7,1.38,0.0);
INSERT INTO "trips" VALUES(73,36,9,3,4,'2025-07-10 17:29:45','2025-07-10 17:34:38',4,1.3,0.4);
INSERT INTO "trips" VALUES(74,19,44,27,30,'2025-07-12 16:40:44','2025-07-12 16:56:43',15,2.83,0.0);
INSERT INTO "trips" VALUES(75,42,80,9,3,'2025-07-12 18:12:48','2025-07-12 18:24:58',12,2.33,3.4);
INSERT INTO "trips" VALUES(76,27,39,14,17,'2025-07-12 21:30:58','2025-07-12 21:40:00',9,2.69,4.15);
INSERT INTO "trips" VALUES(77,60,67,8,7,'2025-07-13 14:32:27','2025-07-13 14:34:40',2,0.51,0.2);
INSERT INTO "trips" VALUES(78,25,75,3,10,'2025-07-14 08:23:56','2025-07-14 09:44:34',80,14.89,17.0);
INSERT INTO "trips" VALUES(79,2,20,17,18,'2025-07-14 16:51:19','2025-07-14 17:12:18',20,4.6,5.0);
INSERT INTO "trips" VALUES(80,19,35,29,30,'2025-07-15 17:52:13','2025-07-15 17:57:26',5,1.11,2.0);
INSERT INTO "trips" VALUES(81,18,65,18,20,'2025-07-17 08:57:36','2025-07-17 09:24:27',26,4.45,0.0);
INSERT INTO "trips" VALUES(82,4,26,12,9,'2025-07-19 17:04:06','2025-07-19 17:30:44',26,2.19,0.0);
INSERT INTO "trips" VALUES(83,41,59,23,22,'2025-07-20 13:08:48','2025-07-20 13:12:01',3,0.94,0.3);
INSERT INTO "trips" VALUES(84,51,16,26,22,'2025-07-20 20:09:18','2025-07-20 21:20:20',71,16.85,15.2);
INSERT INTO "trips" VALUES(85,48,59,22,24,'2025-07-22 07:05:29','2025-07-22 07:09:28',3,0.46,0.0);
INSERT INTO "trips" VALUES(86,15,35,27,28,'2025-07-22 09:24:28','2025-07-22 09:29:12',4,0.87,2.4);
INSERT INTO "trips" VALUES(87,21,64,3,2,'2025-07-22 10:14:06','2025-07-22 11:10:19',56,0.95,6.1);
INSERT INTO "trips" VALUES(88,9,58,19,13,'2025-07-22 13:41:11','2025-07-22 13:53:49',12,2.5,0.0);
INSERT INTO "trips" VALUES(89,38,76,13,13,'2025-07-24 13:04:19','2025-07-24 13:13:06',8,1.9,0.8);
INSERT INTO "trips" VALUES(90,32,9,5,8,'2025-07-25 09:31:25','2025-07-25 09:48:29',17,4.44,1.7);
INSERT INTO "trips" VALUES(91,24,14,23,24,'2025-07-25 09:37:09','2025-07-25 10:11:47',34,0.98,12.9);
INSERT INTO "trips" VALUES(92,47,78,3,9,'2025-07-27 12:53:29','2025-07-27 13:03:36',10,2.57,4.5);
INSERT INTO "trips" VALUES(93,33,53,1,1,'2025-07-28 08:22:03','2025-07-28 08:54:16',32,5.83,0.5);
INSERT INTO "trips" VALUES(94,41,66,24,25,'2025-07-29 15:08:38','2025-07-29 15:26:35',17,4.02,1.7);
INSERT INTO "trips" VALUES(95,41,59,26,22,'2025-07-29 19:34:21','2025-07-29 20:34:09',59,15.72,6.4);
INSERT INTO "trips" VALUES(96,7,46,4,7,'2025-08-01 12:21:15','2025-08-01 12:47:06',25,3.81,0.0);
INSERT INTO "trips" VALUES(97,11,30,19,16,'2025-08-01 20:03:57','2025-08-01 20:10:44',6,1.4,3.1);
INSERT INTO "trips" VALUES(98,56,10,3,7,'2025-08-02 10:29:54','2025-08-02 10:42:58',13,2.38,0.0);
INSERT INTO "trips" VALUES(99,3,41,16,21,'2025-08-02 16:48:25','2025-08-02 17:03:53',15,2.52,4.0);
INSERT INTO "trips" VALUES(100,10,41,21,15,'2025-08-02 18:48:14','2025-08-02 18:53:55',5,1.35,2.75);
INSERT INTO "trips" VALUES(101,6,32,16,15,'2025-08-03 12:57:44','2025-08-03 13:21:11',23,1.89,0.0);
INSERT INTO "trips" VALUES(102,20,20,3,3,'2025-08-03 13:09:02','2025-08-03 13:36:30',27,6.71,6.4);
INSERT INTO "trips" VALUES(103,4,19,8,1,'2025-08-03 13:09:03','2025-08-03 13:16:23',7,1.6,2.4);
INSERT INTO "trips" VALUES(104,50,78,1,12,'2025-08-04 08:24:41','2025-08-04 08:30:59',6,1.88,3.1);
INSERT INTO "trips" VALUES(105,51,8,24,26,'2025-08-04 22:36:02','2025-08-04 23:36:25',60,15.99,0.5);
INSERT INTO "trips" VALUES(106,49,14,26,26,'2025-08-05 13:22:10','2025-08-05 13:40:09',17,4.27,4.4);
INSERT INTO "trips" VALUES(107,20,53,2,6,'2025-08-07 08:01:07','2025-08-07 08:10:57',9,1.42,0.0);
INSERT INTO "trips" VALUES(108,49,10,25,24,'2025-08-07 19:43:19','2025-08-07 20:02:55',19,3.98,0.0);
INSERT INTO "trips" VALUES(109,10,41,20,13,'2025-08-09 08:17:27','2025-08-09 08:33:59',16,0.63,6.6);
INSERT INTO "trips" VALUES(110,51,16,22,24,'2025-08-09 18:57:37','2025-08-09 19:00:10',2,0.39,1.4);
INSERT INTO "trips" VALUES(111,20,23,4,2,'2025-08-10 08:07:25','2025-08-10 08:42:09',34,2.27,7.8);
INSERT INTO "trips" VALUES(112,8,26,5,12,'2025-08-11 08:13:22','2025-08-11 08:51:54',38,3.78,4.3);
INSERT INTO "trips" VALUES(113,57,10,3,3,'2025-08-11 11:41:25','2025-08-11 12:06:41',25,4.24,0.0);
INSERT INTO "trips" VALUES(114,23,79,17,19,'2025-08-12 18:34:53','2025-08-12 18:40:03',5,0.77,2.0);
INSERT INTO "trips" VALUES(115,3,6,18,14,'2025-08-12 19:20:40','2025-08-12 19:36:32',15,3.57,4.0);
INSERT INTO "trips" VALUES(116,11,76,18,21,'2025-08-13 08:11:03','2025-08-13 08:18:51',7,1.64,0.7);
INSERT INTO "trips" VALUES(117,3,12,13,14,'2025-08-13 08:13:00','2025-08-13 08:18:55',5,0.91,2.0);
INSERT INTO "trips" VALUES(118,40,59,22,24,'2025-08-13 09:07:42','2025-08-13 09:09:50',2,0.47,0.2);
INSERT INTO "trips" VALUES(119,13,42,1,9,'2025-08-13 11:28:18','2025-08-13 11:41:45',13,3.71,1.3);
INSERT INTO "trips" VALUES(120,54,70,2,3,'2025-08-13 17:59:00','2025-08-13 18:02:59',3,1.01,2.05);
INSERT INTO "trips" VALUES(121,45,78,27,29,'2025-08-14 20:51:25','2025-08-14 21:52:40',61,1.9,13.2);
INSERT INTO "trips" VALUES(122,1,53,1,3,'2025-08-15 07:02:03','2025-08-15 08:07:04',65,1.76,7.5);
INSERT INTO "trips" VALUES(123,29,73,1,3,'2025-08-16 08:03:58','2025-08-16 08:10:16',6,1.49,3.1);
INSERT INTO "trips" VALUES(124,42,21,5,5,'2025-08-16 08:31:03','2025-08-16 08:38:43',7,1.64,0.0);
INSERT INTO "trips" VALUES(125,18,12,13,20,'2025-08-16 14:01:25','2025-08-16 14:26:58',25,0.62,6.0);
INSERT INTO "trips" VALUES(126,31,27,27,27,'2025-08-16 18:40:27','2025-08-16 19:15:47',35,4.64,4.0);
INSERT INTO "trips" VALUES(127,23,34,18,16,'2025-08-17 07:03:47','2025-08-17 08:11:03',67,4.72,1.0);
INSERT INTO "trips" VALUES(128,27,41,16,14,'2025-08-17 18:32:18','2025-08-17 18:39:17',6,1.78,3.1);
INSERT INTO "trips" VALUES(129,35,43,7,9,'2025-08-17 20:11:34','2025-08-17 20:34:44',23,4.18,0.0);
INSERT INTO "trips" VALUES(130,60,70,6,6,'2025-08-18 07:29:34','2025-08-18 07:34:48',5,1.51,2.75);
INSERT INTO "trips" VALUES(131,55,12,14,21,'2025-08-21 15:10:29','2025-08-21 15:19:24',8,2.04,2.6);
INSERT INTO "trips" VALUES(132,17,71,5,1,'2025-08-22 20:13:23','2025-08-22 20:24:19',10,2.21,3.0);
INSERT INTO "trips" VALUES(133,2,68,14,15,'2025-08-23 08:04:49','2025-08-23 08:07:55',3,0.6,0.0);
INSERT INTO "trips" VALUES(134,31,44,29,27,'2025-08-25 07:25:07','2025-08-25 07:33:14',8,2.06,0.8);
INSERT INTO "trips" VALUES(135,1,70,3,4,'2025-08-25 17:53:20','2025-08-25 17:57:25',4,1.14,2.4);
INSERT INTO "trips" VALUES(136,41,66,22,26,'2025-08-26 07:49:58','2025-08-26 09:32:03',102,14.68,11.7);
INSERT INTO "trips" VALUES(137,44,70,5,1,'2025-08-26 13:52:38','2025-08-26 14:02:08',9,2.16,4.15);
INSERT INTO "trips" VALUES(138,42,53,5,1,'2025-08-26 16:55:12','2025-08-26 17:09:35',14,2.43,0.0);
INSERT INTO "trips" VALUES(139,20,53,4,12,'2025-08-26 18:57:37','2025-08-26 19:12:26',14,2.68,0.0);
INSERT INTO "trips" VALUES(140,29,70,1,4,'2025-08-26 20:31:43','2025-08-26 20:41:00',9,2.54,4.15);
INSERT INTO "trips" VALUES(141,43,20,13,16,'2025-08-27 08:43:58','2025-08-27 08:50:25',6,1.62,2.2);
INSERT INTO "trips" VALUES(142,18,39,20,20,'2025-08-27 10:25:36','2025-08-27 10:53:28',27,5.78,6.4);
INSERT INTO "trips" VALUES(143,34,56,16,13,'2025-08-27 15:56:59','2025-08-27 16:04:33',7,1.76,0.0);
INSERT INTO "trips" VALUES(144,57,43,11,9,'2025-08-28 10:56:46','2025-08-28 11:24:18',27,4.41,0.0);
INSERT INTO "trips" VALUES(145,18,76,13,18,'2025-08-28 13:32:04','2025-08-28 14:01:53',29,4.81,0.0);
INSERT INTO "trips" VALUES(146,24,8,22,23,'2025-08-29 20:46:25','2025-08-29 20:49:36',3,1.11,0.3);
INSERT INTO "trips" VALUES(147,5,47,4,10,'2025-08-29 20:47:08','2025-08-29 21:47:23',60,14.07,0.5);
INSERT INTO "trips" VALUES(148,48,26,23,25,'2025-08-30 13:33:31','2025-08-30 13:56:09',22,4.1,0.0);
INSERT INTO "trips" VALUES(149,8,26,5,9,'2025-08-30 17:28:33','2025-08-30 18:08:26',39,3.35,4.4);
INSERT INTO "trips" VALUES(150,40,66,22,26,'2025-08-31 07:06:12','2025-08-31 08:03:41',57,14.15,6.2);
INSERT INTO "trips" VALUES(151,9,39,14,13,'2025-08-31 14:57:20','2025-08-31 15:33:21',36,0.84,8.2);
INSERT INTO "trips" VALUES(152,54,71,1,1,'2025-08-31 18:04:16','2025-08-31 18:16:46',12,3.63,5.2);
INSERT INTO "trips" VALUES(153,60,57,4,9,'2025-08-31 18:31:56','2025-08-31 18:41:06',9,2.56,4.15);
INSERT INTO "trips" VALUES(154,58,14,22,25,'2025-09-02 08:31:56','2025-09-02 08:50:23',18,4.52,4.6);
INSERT INTO "trips" VALUES(155,43,49,13,17,'2025-09-02 13:08:01','2025-09-02 13:38:21',30,3.07,0.0);
INSERT INTO "trips" VALUES(156,36,78,7,2,'2025-09-02 17:46:23','2025-09-02 17:55:56',9,2.13,4.15);
INSERT INTO "trips" VALUES(157,53,25,14,15,'2025-09-04 21:57:12','2025-09-04 22:48:57',51,0.57,11.2);
INSERT INTO "trips" VALUES(158,45,43,28,27,'2025-09-07 08:37:54','2025-09-07 08:42:50',4,0.84,0.0);
INSERT INTO "trips" VALUES(159,23,20,17,13,'2025-09-08 08:10:50','2025-09-08 08:52:02',41,2.8,9.2);
INSERT INTO "trips" VALUES(160,56,5,3,12,'2025-09-08 09:13:22','2025-09-08 09:23:47',10,2.54,3.0);
INSERT INTO "trips" VALUES(161,17,15,3,6,'2025-09-09 09:06:28','2025-09-09 09:12:20',5,0.95,0.0);
INSERT INTO "trips" VALUES(162,14,70,3,5,'2025-09-09 17:38:34','2025-09-09 17:42:47',4,1.17,2.4);
INSERT INTO "trips" VALUES(163,22,12,19,19,'2025-09-10 07:34:14','2025-09-10 07:52:20',18,5.29,7.3);
INSERT INTO "trips" VALUES(164,6,11,15,15,'2025-09-10 07:45:42','2025-09-10 08:24:57',39,8.59,0.5);
INSERT INTO "trips" VALUES(165,23,34,13,19,'2025-09-11 08:24:58','2025-09-11 08:34:28',9,2.09,0.0);
INSERT INTO "trips" VALUES(166,9,25,20,19,'2025-09-11 08:28:12','2025-09-11 08:42:05',13,2.04,3.6);
INSERT INTO "trips" VALUES(167,12,43,9,7,'2025-09-11 16:13:15','2025-09-11 16:40:07',26,4.64,0.0);
INSERT INTO "trips" VALUES(168,49,8,25,25,'2025-09-13 19:23:03','2025-09-13 19:52:53',29,7.16,0.0);
INSERT INTO "trips" VALUES(169,44,70,2,3,'2025-09-14 08:44:08','2025-09-14 08:47:12',3,0.84,2.05);
INSERT INTO "trips" VALUES(170,4,31,9,4,'2025-09-15 07:21:14','2025-09-15 07:31:01',9,2.25,0.0);
INSERT INTO "trips" VALUES(171,34,61,20,14,'2025-09-16 12:08:34','2025-09-16 12:12:58',4,1.11,0.0);
INSERT INTO "trips" VALUES(172,42,70,2,12,'2025-09-16 16:33:19','2025-09-16 17:21:13',47,1.89,10.4);
INSERT INTO "trips" VALUES(173,37,26,1,7,'2025-09-16 18:01:15','2025-09-16 18:09:09',7,1.21,0.0);
INSERT INTO "trips" VALUES(174,36,15,1,12,'2025-09-17 15:25:47','2025-09-17 15:34:36',8,2.13,0.8);
INSERT INTO "trips" VALUES(175,59,19,4,4,'2025-09-17 18:29:13','2025-09-17 19:12:10',42,1.84,9.4);
INSERT INTO "trips" VALUES(176,44,36,2,5,'2025-09-18 19:24:07','2025-09-18 19:33:49',9,2.01,4.15);
INSERT INTO "trips" VALUES(177,20,40,2,6,'2025-09-19 17:33:20','2025-09-19 17:38:28',5,1.24,0.0);
INSERT INTO "trips" VALUES(178,4,18,7,5,'2025-09-20 10:41:21','2025-09-20 11:04:55',23,3.79,0.0);
INSERT INTO "trips" VALUES(179,9,12,17,13,'2025-09-20 17:07:21','2025-09-20 17:24:15',16,3.05,4.2);
INSERT INTO "trips" VALUES(180,43,56,20,13,'2025-09-21 08:08:28','2025-09-21 09:10:16',61,0.67,1.0);
INSERT INTO "trips" VALUES(181,31,50,27,29,'2025-09-21 08:34:58','2025-09-21 08:42:08',7,1.97,0.7);
INSERT INTO "trips" VALUES(182,57,70,1,2,'2025-09-21 09:11:30','2025-09-21 09:14:33',3,0.73,1.6);
INSERT INTO "trips" VALUES(183,14,70,10,5,'2025-09-21 20:13:27','2025-09-21 20:54:42',41,11.83,15.35);
INSERT INTO "trips" VALUES(184,49,28,23,22,'2025-09-22 09:40:38','2025-09-22 09:46:24',5,1.17,0.0);
INSERT INTO "trips" VALUES(185,47,18,2,1,'2025-09-22 10:58:36','2025-09-22 11:01:46',3,0.73,0.3);
INSERT INTO "trips" VALUES(186,7,31,4,1,'2025-09-22 12:03:02','2025-09-22 12:30:18',27,2.56,0.0);
INSERT INTO "trips" VALUES(187,19,50,30,27,'2025-09-22 18:43:56','2025-09-22 19:19:07',35,2.94,0.5);
INSERT INTO "trips" VALUES(188,44,69,2,5,'2025-09-22 19:15:26','2025-09-22 19:24:55',9,1.94,0.9);
INSERT INTO "trips" VALUES(189,17,15,3,1,'2025-09-22 20:28:33','2025-09-22 20:40:32',11,1.63,0.0);
INSERT INTO "trips" VALUES(190,35,63,1,4,'2025-09-23 18:35:34','2025-09-23 18:50:06',14,2.32,3.8);
INSERT INTO "trips" VALUES(191,29,70,3,9,'2025-09-23 18:49:16','2025-09-23 18:57:21',8,2.14,3.8);
INSERT INTO "trips" VALUES(192,52,46,9,7,'2025-09-24 07:45:15','2025-09-24 08:03:18',18,4.4,1.8);
INSERT INTO "trips" VALUES(193,13,63,4,1,'2025-09-24 15:58:18','2025-09-24 16:07:20',9,2.66,4.15);
INSERT INTO "trips" VALUES(194,9,3,17,17,'2025-09-24 16:16:39','2025-09-24 16:54:47',38,6.25,0.5);
INSERT INTO "trips" VALUES(195,2,40,15,17,'2025-09-24 18:40:51','2025-09-24 18:53:58',13,2.49,0.0);
INSERT INTO "trips" VALUES(196,31,31,27,28,'2025-09-25 17:46:51','2025-09-25 17:50:24',3,0.74,0.3);
INSERT INTO "trips" VALUES(197,52,70,7,7,'2025-09-25 19:45:55','2025-09-25 20:00:25',14,3.74,5.9);
INSERT INTO "trips" VALUES(198,6,56,16,15,'2025-09-26 12:07:42','2025-09-26 12:17:16',9,1.87,0.0);
INSERT INTO "trips" VALUES(199,3,25,17,13,'2025-09-26 21:45:24','2025-09-26 22:02:28',17,2.86,4.4);
INSERT INTO "trips" VALUES(200,50,70,12,1,'2025-09-27 19:01:41','2025-09-27 19:08:46',7,2.21,3.45);
INSERT INTO "trips" VALUES(201,22,76,13,21,'2025-09-27 20:54:21','2025-09-27 21:02:47',8,2.51,0.8);
INSERT INTO "trips" VALUES(202,39,54,2,1,'2025-09-28 10:26:57','2025-09-28 10:30:46',3,0.72,2.05);
INSERT INTO "trips" VALUES(203,10,12,19,18,'2025-09-29 07:00:52','2025-09-29 07:13:47',12,3.61,5.2);
INSERT INTO "trips" VALUES(204,23,25,13,20,'2025-09-29 07:17:36','2025-09-29 07:21:24',3,0.63,1.6);
INSERT INTO "trips" VALUES(205,14,43,6,1,'2025-09-29 08:33:37','2025-09-29 08:39:42',6,1.49,0.6);
INSERT INTO "trips" VALUES(206,31,70,30,27,'2025-09-29 13:44:08','2025-09-29 13:54:54',10,2.94,4.5);
INSERT INTO "trips" VALUES(207,20,63,1,2,'2025-09-29 13:54:13','2025-09-29 13:57:21',3,0.61,1.6);
INSERT INTO "trips" VALUES(208,36,26,10,3,'2025-09-29 18:58:43','2025-09-29 19:46:19',47,13.47,5.2);
INSERT INTO "trips" VALUES(209,38,25,18,17,'2025-09-29 19:25:23','2025-09-29 19:57:33',32,3.83,12.2);
INSERT INTO "trips" VALUES(210,31,37,27,29,'2025-09-30 07:18:04','2025-09-30 07:27:00',8,2.05,3.8);
INSERT INTO "trips" VALUES(211,41,45,22,24,'2025-09-30 13:40:21','2025-09-30 13:42:47',2,0.44,0.2);
INSERT INTO "trips" VALUES(212,18,76,15,19,'2025-09-30 17:26:39','2025-09-30 17:36:46',10,1.73,0.0);
INSERT INTO "trips" VALUES(213,52,64,8,1,'2025-09-30 18:20:00','2025-09-30 18:27:07',7,1.88,0.7);
INSERT INTO "trips" VALUES(214,28,33,14,20,'2025-10-01 08:37:39','2025-10-01 08:43:50',6,1.03,0.0);
INSERT INTO "trips" VALUES(215,11,25,19,18,'2025-10-01 09:04:42','2025-10-01 09:20:11',15,4.09,6.25);
INSERT INTO "trips" VALUES(216,40,59,22,22,'2025-10-01 18:49:09','2025-10-01 19:12:54',23,5.97,2.3);
INSERT INTO "trips" VALUES(217,9,25,15,16,'2025-10-01 19:24:25','2025-10-01 19:35:58',11,2.0,3.2);
INSERT INTO "trips" VALUES(218,45,44,27,27,'2025-10-01 19:28:20','2025-10-01 20:03:24',35,5.65,0.5);
INSERT INTO "trips" VALUES(219,35,26,5,1,'2025-10-02 07:58:11','2025-10-02 08:22:42',24,2.53,0.0);
INSERT INTO "trips" VALUES(220,11,3,15,20,'2025-10-02 09:26:38','2025-10-02 09:31:01',4,1.29,0.4);
INSERT INTO "trips" VALUES(221,26,37,30,29,'2025-10-02 18:40:14','2025-10-02 18:45:51',5,1.22,2.0);
INSERT INTO "trips" VALUES(222,29,69,10,7,'2025-10-03 08:51:41','2025-10-03 09:51:10',59,10.06,6.4);
INSERT INTO "trips" VALUES(223,53,4,17,19,'2025-10-03 09:15:03','2025-10-03 09:21:47',6,0.89,0.0);
INSERT INTO "trips" VALUES(224,40,2,22,23,'2025-10-03 17:25:56','2025-10-03 17:30:19',4,0.99,2.4);
INSERT INTO "trips" VALUES(225,41,49,23,22,'2025-10-03 21:30:32','2025-10-03 21:35:46',5,1.14,0.5);
INSERT INTO "trips" VALUES(226,9,56,16,15,'2025-10-04 07:23:09','2025-10-04 07:32:22',9,1.69,0.0);
INSERT INTO "trips" VALUES(227,40,49,26,24,'2025-10-04 07:45:10','2025-10-04 08:35:48',50,15.94,5.5);
INSERT INTO "trips" VALUES(228,55,20,20,16,'2025-10-05 09:35:17','2025-10-05 10:20:54',45,1.12,10.0);
INSERT INTO "trips" VALUES(229,38,39,18,16,'2025-10-05 16:11:23','2025-10-05 16:23:57',12,3.97,5.2);
INSERT INTO "trips" VALUES(230,18,12,14,14,'2025-10-06 14:22:02','2025-10-06 15:33:20',71,7.77,15.2);
INSERT INTO "trips" VALUES(231,57,75,10,9,'2025-10-06 18:57:48','2025-10-06 19:46:36',48,12.82,10.6);
INSERT INTO "trips" VALUES(232,46,25,18,21,'2025-10-07 20:50:56','2025-10-07 20:56:56',6,1.62,2.2);
INSERT INTO "trips" VALUES(233,5,31,1,2,'2025-10-08 08:09:56','2025-10-08 08:13:59',4,0.7,0.0);
INSERT INTO "trips" VALUES(234,15,50,29,27,'2025-10-08 08:14:20','2025-10-08 08:20:52',6,2.01,0.6);
INSERT INTO "trips" VALUES(235,46,7,16,13,'2025-10-08 18:15:22','2025-10-08 18:22:00',6,1.35,0.0);
INSERT INTO "trips" VALUES(236,52,46,2,9,'2025-10-08 18:56:23','2025-10-08 19:04:38',8,2.45,0.8);
INSERT INTO "trips" VALUES(237,39,5,11,9,'2025-10-09 07:21:49','2025-10-09 07:39:42',17,4.54,6.95);
INSERT INTO "trips" VALUES(238,39,43,1,2,'2025-10-09 15:28:42','2025-10-09 15:46:47',18,0.7,1.8);
INSERT INTO "trips" VALUES(239,17,53,10,11,'2025-10-09 15:36:27','2025-10-09 16:50:38',74,10.82,1.0);
INSERT INTO "trips" VALUES(240,40,59,22,25,'2025-10-09 17:58:11','2025-10-09 18:15:38',17,4.55,1.7);
INSERT INTO "trips" VALUES(241,15,44,29,28,'2025-10-10 11:18:16','2025-10-10 11:29:21',11,2.58,1.1);
INSERT INTO "trips" VALUES(242,7,15,7,4,'2025-10-10 13:49:30','2025-10-10 14:04:03',14,3.6,0.0);
INSERT INTO "trips" VALUES(243,9,30,21,18,'2025-10-10 13:52:22','2025-10-10 14:04:18',11,1.64,3.2);
INSERT INTO "trips" VALUES(244,38,79,18,15,'2025-10-10 14:35:59','2025-10-10 14:46:14',10,2.96,4.5);
INSERT INTO "trips" VALUES(245,25,70,3,1,'2025-10-10 18:06:55','2025-10-10 18:14:34',7,1.46,2.4);
INSERT INTO "trips" VALUES(246,38,25,15,18,'2025-10-10 21:23:36','2025-10-10 21:35:16',11,2.55,4.85);
INSERT INTO "trips" VALUES(247,15,50,27,30,'2025-10-11 16:39:40','2025-10-11 16:54:24',14,3.38,1.4);
INSERT INTO "trips" VALUES(248,40,45,24,22,'2025-10-12 17:29:47','2025-10-12 17:31:51',2,0.47,0.2);
INSERT INTO "trips" VALUES(249,57,36,4,3,'2025-10-13 08:30:31','2025-10-13 08:37:25',6,1.28,2.2);
INSERT INTO "trips" VALUES(250,32,23,3,8,'2025-10-13 10:06:26','2025-10-13 10:21:28',15,3.33,6.25);
INSERT INTO "trips" VALUES(251,24,8,22,26,'2025-10-14 12:55:19','2025-10-14 14:16:35',81,14.61,9.1);
INSERT INTO "trips" VALUES(252,13,70,1,2,'2025-10-14 19:23:44','2025-10-14 19:25:47',2,0.6,1.7);
INSERT INTO "trips" VALUES(253,45,37,29,27,'2025-10-15 20:31:03','2025-10-15 20:43:47',12,1.99,3.4);
INSERT INTO "trips" VALUES(254,17,53,5,1,'2025-10-16 13:19:59','2025-10-16 13:51:40',31,2.35,0.5);
INSERT INTO "trips" VALUES(255,55,39,13,14,'2025-10-17 12:13:15','2025-10-17 12:18:21',5,0.89,2.0);
INSERT INTO "trips" VALUES(256,20,69,2,1,'2025-10-17 18:23:37','2025-10-17 18:27:24',3,0.72,0.0);
INSERT INTO "trips" VALUES(257,32,1,9,6,'2025-10-17 18:52:31','2025-10-17 19:07:21',14,3.59,1.4);
INSERT INTO "trips" VALUES(258,56,62,3,9,'2025-10-18 18:57:33','2025-10-18 19:37:51',40,2.44,0.5);
INSERT INTO "trips" VALUES(259,28,40,16,17,'2025-10-18 19:59:35','2025-10-18 20:10:17',10,1.69,0.0);
INSERT INTO "trips" VALUES(260,36,70,6,1,'2025-10-18 20:03:30','2025-10-18 20:10:01',6,1.53,3.1);
INSERT INTO "trips" VALUES(261,25,60,8,3,'2025-10-18 20:07:48','2025-10-18 20:22:53',15,3.11,0.0);
INSERT INTO "trips" VALUES(262,2,22,15,18,'2025-10-18 22:04:14','2025-10-18 22:17:58',13,2.83,3.6);
INSERT INTO "trips" VALUES(263,20,43,3,1,'2025-10-18 22:58:07','2025-10-18 23:04:00',5,1.35,0.0);
INSERT INTO "trips" VALUES(264,47,42,3,3,'2025-10-19 08:17:07','2025-10-19 08:41:03',23,7.49,2.3);
INSERT INTO "trips" VALUES(265,57,53,1,8,'2025-10-19 18:32:51','2025-10-19 18:42:18',9,1.88,0.0);
INSERT INTO "trips" VALUES(266,38,34,14,14,'2025-10-19 19:36:18','2025-10-19 20:01:46',25,6.45,2.5);
INSERT INTO "trips" VALUES(267,19,37,30,29,'2025-10-20 17:36:51','2025-10-20 17:45:39',8,1.31,2.6);
INSERT INTO "trips" VALUES(268,19,50,27,30,'2025-10-21 17:04:12','2025-10-21 17:19:31',15,2.98,0.0);
INSERT INTO "trips" VALUES(269,8,30,9,8,'2025-10-21 18:04:27','2025-10-21 18:21:25',16,4.5,6.6);
INSERT INTO "trips" VALUES(270,38,32,15,20,'2025-10-21 18:10:40','2025-10-21 18:17:39',6,1.25,0.6);
INSERT INTO "trips" VALUES(271,43,25,20,13,'2025-10-21 19:15:51','2025-10-21 19:19:16',3,0.67,1.6);
INSERT INTO "trips" VALUES(272,49,59,24,22,'2025-10-22 19:39:29','2025-10-22 20:24:37',45,0.37,0.5);
INSERT INTO "trips" VALUES(273,55,33,16,16,'2025-10-23 19:44:15','2025-10-23 20:07:32',23,3.93,0.0);
INSERT INTO "trips" VALUES(274,14,69,5,4,'2025-10-24 17:32:46','2025-10-24 17:37:46',5,1.2,0.5);
INSERT INTO "trips" VALUES(275,17,71,1,7,'2025-10-24 19:44:32','2025-10-24 20:21:11',36,1.11,8.2);
INSERT INTO "trips" VALUES(276,40,45,24,23,'2025-10-25 08:30:26','2025-10-25 08:35:20',4,1.02,0.4);
INSERT INTO "trips" VALUES(277,18,40,15,19,'2025-10-25 09:36:10','2025-10-25 10:18:56',42,1.8,0.5);
INSERT INTO "trips" VALUES(278,43,12,14,20,'2025-10-25 18:20:21','2025-10-25 18:26:15',5,0.98,2.0);
INSERT INTO "trips" VALUES(279,55,40,13,20,'2025-10-25 21:17:08','2025-10-25 21:20:27',3,0.66,0.0);
INSERT INTO "trips" VALUES(280,27,7,20,14,'2025-10-26 07:49:19','2025-10-26 08:04:15',14,0.91,1.4);
INSERT INTO "trips" VALUES(281,60,26,5,11,'2025-10-26 20:02:57','2025-10-26 20:16:28',13,4.11,1.3);
INSERT INTO "trips" VALUES(282,37,75,2,5,'2025-10-27 07:06:18','2025-10-27 07:15:24',9,1.98,2.8);
INSERT INTO "trips" VALUES(283,55,7,13,19,'2025-10-27 10:17:56','2025-10-27 10:30:07',12,2.03,0.0);
INSERT INTO "trips" VALUES(284,31,50,27,29,'2025-10-28 17:14:52','2025-10-28 17:21:33',6,1.77,0.6);
INSERT INTO "trips" VALUES(285,55,40,21,14,'2025-10-28 17:34:22','2025-10-28 17:42:02',7,1.68,0.0);
INSERT INTO "trips" VALUES(286,46,34,19,15,'2025-10-29 07:21:34','2025-10-29 07:29:50',8,1.83,0.0);
INSERT INTO "trips" VALUES(287,51,72,22,24,'2025-10-29 08:37:40','2025-10-29 08:40:20',2,0.48,0.0);
INSERT INTO "trips" VALUES(288,45,50,28,27,'2025-10-29 12:19:11','2025-10-29 12:25:06',5,0.72,0.0);
INSERT INTO "trips" VALUES(289,60,10,1,4,'2025-10-29 19:41:48','2025-10-29 19:54:39',12,3.0,1.2);
INSERT INTO "trips" VALUES(290,15,50,30,29,'2025-10-30 09:26:55','2025-10-30 10:19:11',52,1.31,5.7);
INSERT INTO "trips" VALUES(291,47,70,7,8,'2025-10-30 09:35:44','2025-10-30 09:38:35',2,0.58,1.7);
INSERT INTO "trips" VALUES(292,16,68,11,11,'2025-10-30 13:00:02','2025-10-30 13:14:14',14,2.26,0.0);
INSERT INTO "trips" VALUES(293,3,64,13,20,'2025-10-30 22:44:27','2025-10-30 22:48:03',3,0.64,0.0);
INSERT INTO "trips" VALUES(294,22,38,17,17,'2025-10-31 07:50:29','2025-10-31 08:19:04',28,8.86,2.8);
INSERT INTO "trips" VALUES(295,19,27,27,27,'2025-10-31 15:45:39','2025-10-31 16:17:02',31,5.05,0.5);
INSERT INTO "trips" VALUES(296,55,31,16,15,'2025-10-31 17:00:05','2025-10-31 17:07:56',7,1.78,0.0);
INSERT INTO "trips" VALUES(297,55,25,16,16,'2025-10-31 17:34:39','2025-10-31 18:08:28',33,7.11,7.6);
INSERT INTO "trips" VALUES(298,55,25,16,18,'2025-10-31 17:37:58','2025-10-31 18:47:56',69,5.16,14.8);
INSERT INTO "trips" VALUES(299,18,12,16,17,'2025-10-31 17:43:26','2025-10-31 17:55:10',11,2.03,3.2);
INSERT INTO "trips" VALUES(300,5,67,3,10,'2025-10-31 19:15:17','2025-10-31 20:36:25',81,12.83,1.0);
CREATE TABLE maintenance (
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
);
INSERT INTO "maintenance" VALUES(1,42,3,'2025-02-19','2025-02-20','brakes','front brake cable replaced',43.8,'closed');
INSERT INTO "maintenance" VALUES(2,18,15,'2025-02-21','2025-02-22','flat_tire','front tyre punctured',18.42,'closed');
INSERT INTO "maintenance" VALUES(3,32,6,'2025-02-22','2025-03-02','lights','front LED replaced',19.56,'closed');
INSERT INTO "maintenance" VALUES(4,24,24,'2025-03-05','2025-03-10','brakes','brakes squeaking, adjusted',15.45,'closed');
INSERT INTO "maintenance" VALUES(5,56,2,'2025-03-14','2025-03-17','frame','basket broken',108.19,'closed');
INSERT INTO "maintenance" VALUES(6,19,27,'2025-03-23','2025-03-24','brakes','front brake cable replaced',43.59,'closed');
INSERT INTO "maintenance" VALUES(7,3,15,'2025-04-18','2025-04-21','brakes','front brake cable replaced',21.22,'closed');
INSERT INTO "maintenance" VALUES(8,4,11,'2025-04-23','2025-04-23','brakes','brakes squeaking, adjusted',23.52,'closed');
INSERT INTO "maintenance" VALUES(9,8,9,'2025-06-05','2025-06-10','brakes','rear brake pads worn',24.84,'closed');
INSERT INTO "maintenance" VALUES(10,18,15,'2025-06-06','2025-06-07','brakes','rear brake pads worn',38.69,'closed');
INSERT INTO "maintenance" VALUES(11,7,5,'2025-06-07','2025-06-08','chain','chain replaced',31.47,'closed');
INSERT INTO "maintenance" VALUES(12,6,20,'2025-06-10','2025-06-11','lights','rear light not working',19.46,'closed');
INSERT INTO "maintenance" VALUES(13,29,10,'2025-06-16','2025-06-16','brakes','brakes squeaking, adjusted',42.09,'closed');
INSERT INTO "maintenance" VALUES(14,30,6,'2025-06-16','2025-06-18','flat_tire','slow leak, inner tube replaced',15.79,'closed');
INSERT INTO "maintenance" VALUES(15,15,27,'2025-06-23','2025-06-24','lights','front LED replaced',16.26,'closed');
INSERT INTO "maintenance" VALUES(16,15,27,'2025-06-26','2025-07-04','frame','bent fork after crash',49.44,'closed');
INSERT INTO "maintenance" VALUES(17,12,1,'2025-06-30','2025-07-08','flat_tire','rear tyre punctured',23.03,'closed');
INSERT INTO "maintenance" VALUES(18,31,27,'2025-07-05','2025-07-10','flat_tire','front tyre punctured',17.73,'closed');
INSERT INTO "maintenance" VALUES(19,21,1,'2025-07-12','2025-07-13','lights','dynamo wiring fixed',10.49,'closed');
INSERT INTO "maintenance" VALUES(20,26,30,'2025-07-13','2025-07-18','frame','kickstand replaced',86.2,'closed');
INSERT INTO "maintenance" VALUES(21,35,1,'2025-07-14','2025-07-22','flat_tire','rear tyre punctured',23.1,'closed');
INSERT INTO "maintenance" VALUES(22,1,11,'2025-07-31','2025-08-01','frame','basket broken',84.35,'closed');
INSERT INTO "maintenance" VALUES(23,35,7,'2025-08-05','2025-08-10','lights','dynamo wiring fixed',13.03,'closed');
INSERT INTO "maintenance" VALUES(24,18,21,'2025-08-15','2025-08-16','brakes','brakes squeaking, adjusted',33.01,'closed');
INSERT INTO "maintenance" VALUES(25,30,6,'2025-08-20','2025-08-20','lights','front LED replaced',10.71,'closed');
INSERT INTO "maintenance" VALUES(26,35,1,'2025-08-22','2025-08-22','lights','front LED replaced',18.12,'closed');
INSERT INTO "maintenance" VALUES(27,52,2,'2025-08-26','2025-08-26','battery','battery not charging',64.67,'closed');
INSERT INTO "maintenance" VALUES(28,16,2,'2025-09-01','2025-09-04','chain','chain replaced',16.84,'closed');
INSERT INTO "maintenance" VALUES(29,49,23,'2025-09-05','2025-09-13','frame','bent fork after crash',77.31,'closed');
INSERT INTO "maintenance" VALUES(30,31,27,'2025-09-07','2025-09-08','battery','battery cell fault, module replaced',82.83,'closed');
INSERT INTO "maintenance" VALUES(31,9,17,'2025-09-09','2025-09-14','brakes','brakes squeaking, adjusted',23.84,'closed');
INSERT INTO "maintenance" VALUES(32,27,17,'2025-09-11','2025-09-12','lights','rear light not working',9.56,'closed');
INSERT INTO "maintenance" VALUES(33,51,26,'2025-09-14','2025-09-16','lights','rear light not working',10.87,'closed');
INSERT INTO "maintenance" VALUES(34,7,5,'2025-09-27','2025-10-05','frame','basket broken',27.3,'closed');
INSERT INTO "maintenance" VALUES(35,27,18,'2025-09-27','2025-09-30','brakes','rear brake pads worn',33.21,'closed');
INSERT INTO "maintenance" VALUES(36,24,26,'2025-10-09','2025-10-11','flat_tire','front tyre punctured',13.21,'closed');
INSERT INTO "maintenance" VALUES(37,27,17,'2025-10-20','2025-10-28','lights','front LED replaced',9.1,'closed');
INSERT INTO "maintenance" VALUES(38,26,30,'2025-10-22','2025-10-27','flat_tire','slow leak, inner tube replaced',20.84,'closed');
INSERT INTO "maintenance" VALUES(39,27,17,'2025-11-09','2025-11-21','battery','battery not charging',109.82,'closed');
INSERT INTO "maintenance" VALUES(40,55,19,'2025-11-15','2025-11-17','flat_tire','rear tyre punctured',20.49,'closed');
INSERT INTO "maintenance" VALUES(41,11,15,'2025-11-24',NULL,'lights','front LED replaced',NULL,'in_progress');
INSERT INTO "maintenance" VALUES(42,4,9,'2025-11-25',NULL,'chain','derailleur realigned',NULL,'in_progress');
INSERT INTO "maintenance" VALUES(43,43,20,'2025-11-30',NULL,'brakes','rear brake pads worn',NULL,'in_progress');
INSERT INTO "maintenance" VALUES(44,2,17,'2025-12-08',NULL,'frame','kickstand replaced',NULL,'open');
INSERT INTO "maintenance" VALUES(45,27,17,'2025-12-09',NULL,'lights','rear light not working',NULL,'open');
COMMIT;
