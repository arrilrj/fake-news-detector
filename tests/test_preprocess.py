import unittest

from src.preprocess import clean_text, count_words


class CleanTextTests(unittest.TestCase):
    def test_lowercases_and_removes_punctuation(self):
        self.assertEqual(clean_text("Hello, WORLD!!!"), "hello world")

    def test_removes_urls(self):
        self.assertEqual(clean_text("Read this https://example.com/a now"), "read this now")

    def test_removes_reuters_dateline(self):
        self.assertEqual(clean_text("WASHINGTON (Reuters) - Officials met today."), "officials met today")

    def test_handles_non_text(self):
        self.assertEqual(clean_text(None), "")

    def test_count_words(self):
        self.assertEqual(count_words("one two three"), 3)
        self.assertEqual(count_words(None), 0)


if __name__ == "__main__":
    unittest.main()
