# Taking EVRoute to market — what is ready, what must happen first

This is an engineering and business checklist, not legal advice. Before charging customers, get advice from a lawyer (and an accountant) in the country where you incorporate.

## 1. What the code already does
- **Driver app (B2C):** a PWA that installs on phones, with India and Europe, 20 vehicles, live mode, saved trips, GPX export, sharing, and five languages (EN/DE/NL/FR/HI).
- **Fleet (B2B):** vehicles, jobs, Hungarian dispatch under a risk target, a KPI dashboard, a demo fleet, API keys and tenant isolation (tested).
- **Platform:** plans and quotas (free / pro / fleet / enterprise), per-IP and per-key rate limits, scrypt password hashing, hashed tokens and keys, GDPR export (Art. 15/20) and erasure (Art. 17), OpenAPI docs, Docker, and a compose file with self-hosted OSRM.

## 2. Data licences — must fix before you take money
| Service | Free use | Commercial use |
|---|---|---|
| **OSRM public demo** (`router.project-osrm.org`) | light, non-commercial testing | **Not allowed for production.** Self-host OSRM (see `docker-compose.yml`) or buy a routing API, then set `EVROUTE_OSRM_URL`. |
| **Open-Meteo** free API | non-commercial, < 10 000 calls/day | Needs a **paid subscription** (`EVROUTE_METEO_URL=https://customer-api.open-meteo.com`, `EVROUTE_METEO_KEY`). Data is CC BY 4.0, so show attribution. |
| **Open Charge Map** | free API key | Data has **mixed licences** per data provider. Keep the attribution, check each provider's terms, and consider a commercial charger-data feed (e.g. CPO roaming hubs) for reliability and real-time availability. |
| **Nominatim** (OSM geocoding) | max ~1 request/second, no heavy use | Self-host, or use a commercial geocoder. |
| **OpenStreetMap tiles** (`tile.openstreetmap.org`) | light use with attribution | Use a commercial tile provider, or self-host tiles. |

## 3. Product and safety
- **Replace synthetic hubs with real data** everywhere you sell. Built-in mode is for research and demos; label it that way, as the app already does.
- **Validate the energy model on real driving logs** for each vehicle you list: fleet telematics, OBD-II logs or public datasets. Then re-run calibration per market. The transfer study shows that a few hundred local trips are enough to recalibrate.
- Add **real-time charger availability** (OCPI feeds via a roaming hub) and broken-charger reporting.
- **Liability:** put clear terms in place ("advisory, check charger status, drive safely"), and get professional-indemnity insurance before fleet contracts.
- **Payments:** wire Stripe (or Razorpay for India) and call `store.set_plan` only from the payment webhook. Set `EVROUTE_DEMO_BILLING=0`.

## 4. GDPR (Europe) / DPDP Act 2023 (India)
- Already in place: data minimisation (no location tracking, and trips are saved only when logged in), export, erasure, hashed secrets.
- Still to add: a privacy policy and terms pages, a cookie notice if you add analytics, a Data Processing Agreement template for fleet customers, EU hosting (e.g. Frankfurt or Amsterdam region), backups and retention rules, breach procedure, and a record of processing.

## 5. Business model (draft, to validate with customers)
| Plan | Indicative price | Customer |
|---|---|---|
| Driver Free | €0 | individual EV drivers (acquisition) |
| Driver Pro | €4.99 / month | frequent long-distance drivers |
| Fleet | €9 / vehicle / month | delivery, rental, taxi, field-service fleets with vans |
| Enterprise / API | contract | OEMs, CPOs, leasing companies, map apps |

**Go-to-market idea.** Start with one niche where winter risk costs money, such as electric van fleets in the Netherlands or Germany. Run a free pilot on 10–20 vans, log real consumption, then show the calibrated stranding and lateness numbers in a case study.

## 6. Production checklist
- [ ] HTTPS (reverse proxy such as Caddy or nginx), real domain, `EVROUTE_CORS` set to your domain
- [ ] PostgreSQL instead of SQLite when running more than one server
- [ ] Monitoring (uptime, error tracking), log retention, backups
- [ ] Load test `/api/plan` and `/api/fleet/dispatch`, and move large dispatches to a background queue
- [ ] Security review (dependency scanning, rate limits behind proxy, account lockout, email verification, password reset)
