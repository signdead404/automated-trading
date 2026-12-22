# Corporate-action and source audit

The saved hourly archive was inspected read-only. Every reported overlap ratio compares the 09:15 open for the same 13 trading dates from 21 July through 6 August 2025. No price or volume file was adjusted.

| Ticker | Minute / 15-minute open | Observed archive join | Official event |
|---|---:|---|---|
| KOTAKBANK | 0.2000 | −80.23% from 6 August close to 7 August open | [5-for-1 split, ex 14 January 2026](https://nsearchives.nseindia.com/content/circulars/FAOP72049.pdf) |
| HDFCBANK | 0.5000 | −50.14% at the same join | [1-for-1 bonus, 27 August 2025 company record date](https://nsearchives.nseindia.com/corporate/HDFCBANK_01082025173236_SEDisclosure01Aug2025.pdf). The derivatives circular separately lists [26 August](https://nsearchives.nseindia.com/content/circulars/FAOP69840.pdf). |
| NESTLEIND | 0.5000 | −49.94% at the same join | [1-for-1 bonus, 8 August 2025 record date](https://nsearchives.nseindia.com/corporate/NESTLEIND1_29072025190707_Recorddatebonussigned.pdf) |
| TMPV | 0.6885 versus old TATAMOTORS | The app uses the TMPV minute file; it does not join old TATAMOTORS to it. The merged series opened 13.74% below the previous available close at the demerger. | [14 October 2025 demerger](https://www.nseindia.com/get-quotes/equity?symbol=TMPV) and [subsequent symbol change](https://nsearchives.nseindia.com/content/circulars/FAOP70882.pdf) |

The three extreme August jumps are source-scale differences, not contemporaneous market moves. Their proportions are consistent with retrospectively adjusted minute prices. That observation does not establish the vendor's adjustment convention for all prices, volumes, tickers, or events. A demerger requires separate treatment of the distributed security. Applying the observed ratios to prices or volume would require independently verified adjustment rules.

The new evaluation preserves source prices, isolates rolling history by source segment, and excludes the identified event sessions. It also flags abrupt overnight gaps of 30% or more for feature-window segmentation. This is a protection against observed discontinuities, not a complete corporate-action history. All 50 symbols come from a fixed later constituent snapshot, which creates survivorship bias.
