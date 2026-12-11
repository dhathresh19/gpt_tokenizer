import pathlib
import pickle

class EmptyTestDataException(Exception):
    def __init__(self, msg: str):
        self.msg = msg
        super().__init__(self.msg)

    def __str__(self):
        return f"{self.msg}"

class BasicTokenizer:
    vocab: dict[int, bytes] = {idx: bytes([idx]) for idx in range(256)}
    merges: dict[tuple, int] = {}

    def __init__(self):
        pass

    @staticmethod
    def get_pair_counts(tokens: list[int]):
        counts = {}
        for p1, p2 in zip(tokens, tokens[1:]):
            counts[(p1, p2)] = counts.get((p1, p2), 0) + 1
        return counts

    @staticmethod
    def merge(tokens: list[int], pair: tuple, idx: int):
        ans = []
        i = 0
        while i < len(tokens):
            if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i + 1] == pair[1]:
                ans.append(idx)
                i += 2
            else:
                ans.append(tokens[i])
                i += 1
        return ans
    
    @staticmethod
    def train(text: str, vocab_size: int, verbose: bool=False) -> None:
        if not text:
            raise EmptyTestDataException("TEST DATA CANNOT BE EMPTY!!!!")

        BasicTokenizer.vocab.clear()
        BasicTokenizer.vocab.update({idx: bytes([idx]) for idx in range(256)})
        BasicTokenizer.merges.clear()
        tokens = list(text.encode("utf-8")) # generate raw bytes and then assign them to int 0 ... 255
        merge_factor = vocab_size - 256

        i = 256
        while len(tokens) > 1 and merge_factor > 0:
            pair_counts = BasicTokenizer.get_pair_counts(tokens=tokens)
            top_pair = max(pair_counts, key=pair_counts.get)
            tokens = BasicTokenizer.merge(tokens=tokens, pair=top_pair, idx=i)
            BasicTokenizer.merges[top_pair] = i
            i += 1; merge_factor -= 1

        # self.vocab = {idx: bytes(idx) for idx in range(256)}
        for (p1, p2), idx in BasicTokenizer.merges.items():
            BasicTokenizer.vocab[idx] = BasicTokenizer.vocab[p1] + BasicTokenizer.vocab[p2]
        with open(r"gpt4\tests\vocab.pkl", "wb") as f:
            pickle.dump((BasicTokenizer.vocab, BasicTokenizer.merges), f)

    @staticmethod
    def load(path: str):
        if not path:
            return
        with open(path, "rb") as f:
            vocab, merges = pickle.load(f)

        BasicTokenizer.vocab.clear()
        BasicTokenizer.vocab.update(vocab)

        BasicTokenizer.merges.clear()
        BasicTokenizer.merges.update(merges)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        
        tokens = list(text.encode("utf-8"))
        while len(tokens) > 1:
            pairs = list(zip(tokens, tokens[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            tokens = self.merge(tokens=tokens, pair=pair, idx=self.merges[pair])
        return tokens

    def decode(self, tokens: list[int]) -> str:
        if not tokens:
            return ""

        raw_bytes = b"".join(self.vocab[idx] for idx in tokens)
        return raw_bytes.decode("utf-8", errors="replace")

