import regex as re
import pickle

class RegexTokenizer:
    def __init__(self, pattern: str):
        self.re_pattern = re.compile(pattern)
        self.vocab: dict = {idx: bytes([idx]) for idx in range(256)}
        self.merges: dict = {}

    @staticmethod
    def get_pair_counts(tokens_list: list[list[int]]):
        pair_counts = {}
        for tokens in tokens_list:
            for p1, p2 in zip(tokens, tokens[1:]):
                pair_counts[(p1, p2)] = pair_counts.get((p1, p2), 0) + 1
        return pair_counts

    @staticmethod
    def merge_pairs(tokens_list: list[list[int]], pair: tuple[int, int], idx: int):
        ans = []
        for tokens in tokens_list:
            i = 0
            temp = []
            while i < len(tokens):
                if i < len(tokens) - 1 and pair[0] == tokens[i] and pair[1] == tokens[i + 1]:
                    temp.append(idx)
                    i += 2
                else:
                    temp.append(tokens[i])
                    i += 1
            ans.append(temp)
        return ans

    @classmethod
    def load(cls, file_path: str, pattern: str):
        if not file_path:
            raise ValueError("File path cannot be empty")

        tokenizer = cls(pattern)
        
        with open(file_path, "rb") as f:
            tokenizer.vocab, tokenizer.merges = pickle.load(f)

        return tokenizer

    def train(self, text: str, vocab_size: int) -> None:
        self.merges: dict = {}
        self.vocab: dict = {idx: bytes([idx]) for idx in range(256)}
        word_list = re.findall(self.re_pattern, text)
        tokens_list = [list(word.encode("utf-8")) for word in word_list]
        i = 256
        while i < vocab_size:
            pair_counts = RegexTokenizer.get_pair_counts(tokens_list)
            if not pair_counts:
                break
            top_pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[top_pair] == 1:
                break
            tokens_list = RegexTokenizer.merge_pairs(tokens_list, top_pair, i)
            self.merges[top_pair] = i
            i += 1

        for (p1, p2), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p1] + self.vocab[p2]

        with open(r"gpt4\tests\regex_vocab.pkl", "wb") as f:
            pickle.dump((self.vocab, self.merges), f)

    def decode(self, tokens: list[int]):
        if not tokens:
            return ""
        raw_bytes = [self.vocab[idx] for idx in tokens]
        return b"".join(raw_bytes).decode("utf-8", errors="replace")

    def encode(self, text: str):
        if not text:
            return []
        word_list: list[str] = re.findall(self.re_pattern, text)
        final_tokens = []
        for word in word_list:
            tokens = list(word.encode("utf-8"))
            while len(tokens) > 1:
                pairs = list(zip(tokens, tokens[1:]))
                pair = min(pairs, key=lambda p: self.merges.get(p, float('inf')))
                if pair not in self.merges:
                    break
                idx = self.merges[pair]
                tokens = RegexTokenizer.merge_pairs([tokens], pair, idx)[0]
            final_tokens.extend(tokens)
        return final_tokens
            
    
        

