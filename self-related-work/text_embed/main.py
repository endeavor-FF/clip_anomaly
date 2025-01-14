import gzip
import html
from functools import lru_cache
import torch
import ftfy
import regex as re
from pkg_resources import packaging
from typing import Any, Union, List
from model import CLIP, Load_CLIP, Zero_Parameter
from model import Attention


@lru_cache()
def default_bpe():
    return "/Users/fengfeng/program/paper/clip_anomaly/self-related-work/text_embed/model/bpe_simple_vocab_16e6.txt.gz"


@lru_cache()
def bytes_to_unicode():
    """
    Returns list of utf-8 byte and a corresponding list of unicode strings.
    The reversible bpe codes work on unicode strings.
    This means you need a large # of unicode characters in your vocab if you want to avoid UNKs.
    When you're at something like a 10B token dataset you end up needing around 5K for decent coverage.
    This is a signficant percentage of your normal, say, 32K bpe vocab.
    To avoid that, we want lookup tables between utf-8 bytes and unicode strings.
    And avoids mapping to whitespace/control characters the bpe code barfs on.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2 ** 8):
        if b not in bs:
            bs.append(b)
            cs.append(2 ** 8 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def get_pairs(word):
    """Return set of symbol pairs in a word.
    Word is represented as tuple of symbols (symbols being variable-length strings).
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


def basic_clean(text):
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def whitespace_clean(text):
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


class SimpleTokenizer(object):
    def __init__(self, bpe_path: str = default_bpe()):
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        merges = gzip.open(bpe_path).read().decode("utf-8").split('\n')
        merges = merges[1:49152 - 256 - 2 + 1]
        merges = [tuple(merge.split()) for merge in merges]
        vocab = list(bytes_to_unicode().values())
        vocab = vocab + [v + '</w>' for v in vocab]
        for merge in merges:
            vocab.append(''.join(merge))
        vocab.extend(['<|startoftext|>', '<|endoftext|>', '<|class|>'])
        self.encoder = dict(zip(vocab, range(len(vocab))))
        self.decoder = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks = dict(zip(merges, range(len(merges))))
        self.cache = {'<|class|>': '<|class|>', '<|startoftext|>': '<|startoftext|>',
                      '<|endoftext|>': '<|endoftext|>'}  # Add special token here:  <|class|>
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|<\|class\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+""",
            re.IGNORECASE)

    def bpe(self, token):
        if token in self.cache:
            return self.cache[token]
        word = tuple(token[:-1]) + (token[-1] + '</w>',)
        pairs = get_pairs(word)

        if not pairs:
            return token + '</w>'

        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float('inf')))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except:
                    new_word.extend(word[i:])
                    break

                if word[i] == first and i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_word = tuple(new_word)
            word = new_word
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)
        word = ' '.join(word)
        self.cache[token] = word
        return word

    def encode(self, text):
        bpe_tokens = []
        text = whitespace_clean(basic_clean(text)).lower()
        for token in re.findall(self.pat, text):
            token = ''.join(self.byte_encoder[b] for b in token.encode('utf-8'))
            bpe_tokens.extend(self.encoder[bpe_token] for bpe_token in self.bpe(token).split(' '))
        return bpe_tokens

    def decode(self, tokens):
        text = ''.join([self.decoder[token] for token in tokens])
        text = bytearray([self.byte_decoder[c] for c in text]).decode('utf-8', errors="replace").replace('</w>', ' ')
        return text


_tokenizer = SimpleTokenizer()


def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[
    torch.IntTensor, torch.LongTensor]:
    """
    Returns the tokenized representation of given input string(s)

    Parameters
    ----------
    texts : Union[str, List[str]]
        An input string or a list of input strings to tokenize

    context_length : int
        The context length to use; all CLIP models use 77 as the context length

    truncate: bool
        Whether to truncate the text in case its encoding is longer than the context length

    Returns
    -------
    A two-dimensional tensor containing the resulting tokens, shape = [number of input strings, context_length].
    We return LongTensor when torch version is <1.8.0, since older index_select requires indices to be long.
    """
    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result


tokenizer = tokenize
import torch


class Prompt_Ensemble():
    def __init__(self, cla_len, tokenizer):
        super().__init__()

        self.special_token = '<|class|>'  # special_token denotes the learnable product category

        # self.prompt_templates_abnormal = ["a photo of damaged <|class|>.","a flawed photo of <|class|>.", "a broken photo of <|class|>.", "the photo of damaged <|class|>.","the damaged photo of <|class|>.","a damaged photo of <|class|>.", "<|class|> with defect."]
        # self.prompt_templates_normal = ["a photo of perfect <|class|>.", "a unblemished photo of <|class|>.", "a good photo of <|class|>.", "the photo of perfect <|class|>.","the perfect photo of <|class|>.","a perfect photo of <|class|>.", "<|class|> without defect."]

        # self.prompt_templates_abnormal = ["a photo of flawed <|class|>"]
        # self.prompt_templates_normal = ["a photo of perfec <|class|>"]

        # self.prompt_templates_abnormal = ["a photo of a imperfect <|class|>"]
        # self.prompt_templates_normal = ["a photo of a flawless <|class|>"]

        # self.prompt_templates_abnormal = ["a photo of a abnormal <|class|>."]
        # self.prompt_templates_normal = ["a photo of a normal <|class|>."]

        # self.prompt_templates_abnormal = ["a photo of a damaged <|class|>", "This is a damaged photo of <|class|>", "a damaged photo of <|class|>", "a photo of a <|class|> with defect", "It is a photo of a <|class|> with damage"]
        # self.prompt_templates_normal = ["a photo of a good <|class|>", "This is a good photo of <|class|>", "a good photo of <|class|>", "a photo of a <|class|> without defect", "It is a photo of a <|class|> without damage"]

        # self.prompt_templates_abnormal = ["There is a damaged <|class|> in the photo", "It is a damaged, flawed and broken picture of <|class|>"]
        # self.prompt_templates_normal = ["There is not a damaged <|class|> in the photo", "It is a good, perfect and pristine picture of <|class|>"]

        self.prompt_templates_abnormal = ["a photo of a damaged <|class|>"]
        self.prompt_templates_normal = ["a photo of a good <|class|>"]

        self.tokenizer = tokenizer

    def forward_ensemble(self, model, vison_feature, device, prompt_id=0):
        prompted_sentence_normal = self.tokenizer(self.prompt_templates_normal).to(device)  # (1,77)
        prompted_sentence_abnormal = self.tokenizer(self.prompt_templates_abnormal).to(device)  # (1,77)
        normal_embeddings = model.encode_text(prompted_sentence_normal, vison_feature)
        abnormal_embeddings = model.encode_text(prompted_sentence_abnormal, vison_feature)
        text_prompts = torch.cat([normal_embeddings, abnormal_embeddings], dim=1)

        return text_prompts


if __name__ == '__main__':
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompt_pre = Prompt_Ensemble(2, tokenizer)
    model, preprocess_train, preprocess_test = Load_CLIP(image_size=336,
                                                         name="/Users/fengfeng/Downloads/ViT-L-14-336px.pt",
                                                         device=device)
    attn = model.visual.transformer.resblocks[0].attn
    # v-v
    layers = len(model.visual.transformer.resblocks)
    print(
        f'model.visual.transformer.resblocks({type(model.visual.transformer.resblocks)})'
        f'层数:{len(model.visual.transformer.resblocks)}')
    for i in range(1, layers + 1 - 6):  # surgery 7, maskclip 2
        # Visual.transformer.resblocks[i].attn(MultiheadAttention)
        attn = Attention(1024, 1024, 16, True)
        attn.qkv.weight.data = model.visual.transformer.resblocks[-i].attn.in_proj_weight.clone()
        attn.qkv.bias.data = model.visual.transformer.resblocks[-i].attn.in_proj_bias.clone()
        attn.proj.weight.data = model.visual.transformer.resblocks[-i].attn.out_proj.weight.clone()
        attn.proj.bias.data = model.visual.transformer.resblocks[-i].attn.out_proj.bias.clone()
        model.visual.transformer.resblocks[-i].attn = attn
    print(f'更换完成')
    for i in range(layers):
        print(f"{i+1} layer:{type(model.visual.transformer.resblocks[i].attn)}")
    # class_token = torch.randn(32, 2, 768)
    # dense_feature = torch.randn(32, 1369, 1024)
    # # text_embeddings = prompt_pre.forward_ensemble(model, class_token, device)
    # Zero_try = Zero_Parameter(dim_v=1024, dim_t=768, dim_out=1024).to(device)
    # F_s_a, F_t_a = Zero_try(class_token, dense_feature)
    # print(torch.arange(5))
