# Database shop

CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, city TEXT, vip INTEGER) 
 /* 
 3 example rows: 
 SELECT * FROM "customers" LIMIT 3; 
 id  name  city vip 
 1   Ada  Rome   1 
 2 Bruno Milan   0 
 3 Carla  Rome   0  
 */

CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), amount REAL, placed TEXT) 
 /* 
 3 example rows: 
 SELECT * FROM "orders" LIMIT 3; 
 id customer_id amount     placed 
 1           1  120.5 2026-01-03 
 2           1   80.0 2026-01-09 
 3           2  15.25 2026-01-11  
 */
