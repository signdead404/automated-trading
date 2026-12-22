import unittest

import pandas as pd

from next_session import FEATURES, fit_model, score_fingerprints, score_rows


class NextSessionRepeatability(unittest.TestCase):
    def test_identical_inputs_and_model_produce_identical_scores(self):
        train = pd.DataFrame({feature: [(i + offset) % 7 / 10 for i in range(24)]
                              for offset, feature in enumerate(FEATURES)})
        train["ticker"] = "TEST"
        train["date"] = pd.date_range("2025-01-01", periods=len(train))
        train["next_date"] = train["date"] + pd.Timedelta(days=1)
        train["up"] = [i % 3 != 0 for i in range(len(train))]
        latest = train.iloc[-2:].assign(ticker=["AAA", "BBB"], close=[100., 200.])
        model = fit_model(train, FEATURES)
        expected = score_rows(model, latest)
        self.assertEqual(expected, score_rows(model, latest.copy()))

        refit = fit_model(train.copy(), FEATURES)
        self.assertEqual(expected, score_rows(refit, latest.copy()))
        self.assertEqual(score_fingerprints(train, latest, model), score_fingerprints(train, latest, refit))

        changed = latest.copy()
        changed.loc[changed.index[0], FEATURES[0]] += .01
        original_hashes = score_fingerprints(train, latest, model)
        changed_hashes = score_fingerprints(train, changed, model)
        self.assertNotEqual(original_hashes["scoring_data_sha256"], changed_hashes["scoring_data_sha256"])
        self.assertEqual(original_hashes["model_sha256"], changed_hashes["model_sha256"])
