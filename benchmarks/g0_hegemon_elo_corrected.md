# G0 Corrected Hegemon Elo Report (Post I-1 Fix + 95% Bootstrap CIs)

- **Protocol:** `g0-elo-protocol-v1` (`docs/elo_protocol.md`)
- **Commits:** Prometheus `49299b2`, Hegemon `ae2c94d`
- **Live I-1 Verification:** `builder vs expander (micro)` seed `100000` ended turn `37` with `winners() = [0]` (`type=list`, `winners == [0]` is `True`)

## micro_150t (`micro`, hash `3105f8cd9ba8`, `max_turns=150`, `5` seeds × 2 = `10` games/pairing)

- **Games misscored pre-I-1:** `17/150`
- **Diagnostic only (`<200` games/pairing):** `True`

| Rank | Agent | Corrected Elo | 95% Bootstrap CI | Pre-I-1 Elo | Delta | Wins | Games | Win Rate |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `conqueror` | **1917.2** | [1845.3, 2013.3] | 1839.8 | +77.4 | 40.5 | 50 | 81.0% |
| 2 | `micro_entity_final.zip` | **1831.3** | [1736.1, 1921.3] | 1871.0 | -39.7 | 35.0 | 50 | 70.0% |
| 3 | `builder` | **1752.3** | [1658.9, 1849.1] | 1752.1 | +0.2 | 29.5 | 50 | 59.0% |
| 4 | `sea_conqueror` | **1682.1** | [1601.7, 1769.8] | 1695.6 | -13.5 | 24.5 | 50 | 49.0% |
| 5 | `prometheus_v012` | **1565.7** | [1460.9, 1667.8] | 1555.3 | +10.4 | 16.5 | 50 | 33.0% |
| 6 | `expander` | **1344.0** | [1251.3, 1434.2] | 1368.4 | -24.4 | 4.0 | 50 | 8.0% |

## classic_fixed_120t_opening (`classic`, hash `7789be80abf9`, `max_turns=120`, `5` seeds × 2 = `10` games/pairing)

- **Games misscored pre-I-1:** `0/150`
- **Diagnostic only (`<200` games/pairing):** `True`

| Rank | Agent | Corrected Elo | 95% Bootstrap CI | Pre-I-1 Elo | Delta | Wins | Games | Win Rate |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `classic_entity_transfer.zip` | **1908.1** | [1836.6, 1985.0] | 1911.6 | -3.5 | 38.0 | 50 | 76.0% |
| 2 | `builder` | **1818.0** | [1741.5, 1917.0] | 1819.0 | -1.0 | 31.5 | 50 | 63.0% |
| 3 | `conqueror` | **1779.3** | [1703.8, 1871.0] | 1779.6 | -0.3 | 28.5 | 50 | 57.0% |
| 4 | `sea_conqueror` | **1671.7** | [1583.6, 1748.6] | 1670.4 | +1.3 | 20.0 | 50 | 40.0% |
| 5 | `prometheus_v012` | **1652.3** | [1546.0, 1753.6] | 1650.6 | +1.7 | 18.5 | 50 | 37.0% |
| 6 | `expander` | **1584.4** | [1499.2, 1656.0] | 1581.1 | +3.3 | 13.5 | 50 | 27.0% |
