# SQL patterns

Worked SQLite patterns on neutral examples. Each one runs as written.

## Compare two periods by group
For change, growth, rise, fall, increase, decrease, versus, or from one quarter to another.
Compute both periods in one pass, then subtract.
```sql
WITH t AS (
  SELECT channel,
    SUM(CASE WHEN order_ts >= '2024-01-01' AND order_ts < '2024-04-01' THEN 1 ELSE 0 END) AS before_n,
    SUM(CASE WHEN order_ts >= '2024-04-01' AND order_ts < '2024-07-01' THEN 1 ELSE 0 END) AS after_n
  FROM orders GROUP BY channel)
SELECT channel, before_n, after_n, ROUND((after_n - before_n) * 100.0 / before_n, 2) AS growth_pct
FROM t ORDER BY growth_pct DESC
```
A change in a rate is a difference in percentage points: subtract, don't divide.

## Share of a total
For what share, percentage, proportion, breakdown, mix or split. Divide each group by a
window total, so both use the same rows.
```sql
SELECT priority, COUNT(*) AS n,
  ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS share_pct
FROM support_tickets GROUP BY priority ORDER BY n DESC
```

## Trend by month or quarter
For over time, trend, monthly, quarterly, seasonality. Return one row per period, in order.
```sql
SELECT strftime('%Y', created_ts) || '-Q' || ((CAST(strftime('%m', created_ts) AS INTEGER) + 2) / 3) AS quarter,
  COUNT(*) AS tickets
FROM support_tickets WHERE created_ts IS NOT NULL
GROUP BY quarter ORDER BY quarter
```
For months use strftime('%Y-%m', created_ts).

## Combine two totals without double counting
For a ratio of two measures from different tables, such as amounts per order or per
customer. Joining two detail tables multiplies rows. Aggregate each one first, then join.
```sql
WITH o AS (SELECT customer_id, COUNT(*) AS orders_n FROM orders GROUP BY customer_id),
     s AS (SELECT customer_id, COUNT(*) AS tickets_n FROM support_tickets GROUP BY customer_id)
SELECT ROUND(SUM(COALESCE(s.tickets_n, 0)) * 1.0 / SUM(o.orders_n), 4) AS tickets_per_order
FROM o LEFT JOIN s ON s.customer_id = o.customer_id
```

## Highest, lowest and ranking
For top, bottom, best, worst, largest, smallest, leading. Sort by the computed metric and
LIMIT. Return the metric next to the name, and round only in the final SELECT.
```sql
SELECT p.product_name, p.list_price
FROM products p ORDER BY p.list_price DESC LIMIT 3
```

## Date ranges
For last year, this quarter, a month, or between dates. Dates are text, so use half-open
ranges: >= the first day AND < the day after the last. Never BETWEEN on order_ts: it drops
the last day's times. Q1 starts 01-01, Q2 04-01, Q3 07-01, Q4 10-01.
