# Changelog

All notable changes to BioRecipe AI are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] — 2026-05-31

### Added
- Initial public release
- `NPKDecoupledModel` — mixture-of-experts architecture with temperature-scaled gate
- Physics-informed MUE loss for monotonicity enforcement
- Curriculum loss scheduler (balance / entropy / economy warm-up)
- Brute-force global grid search (`find_optimal_npk`)
- ROI-based economic recipe search (`get_economic_recipe`)
- Correlated Monte Carlo quality-control report
- Timestamped structured logging system
- Model checkpoint saving (`best_model.pt`)
- `config.example.yaml` template for portable configuration
- `requirements.txt` with pinned dependency versions