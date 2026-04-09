import collections;
import torch;
import torch.nn as nn;
import torch.nn.functional as F;
import numpy as np;
import tqdm;
import matplotlib.pyplot as plt
from getData import all_text;


vocab_size = 256;

def encode(s):
    return list(s.encode('utf-8'));


def decode(l):
    return bytes(l).decode('utf-8', errors='ignore');

data = torch.tensor(encode(all_text), dtype=torch.long);
n = int(0.9*len(data));
train_data = data[:n];
val_data = data[n:];
block_size = 256;

def get_batch(split):
    data = train_data if split == 'train' else val_data;
    batch_size = 64;
    ix = torch.randint(len(data) - block_size, (batch_size,));
    x = torch.stack([data[i:i+block_size] for i in ix]);
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]);
    device = 'cuda' if torch.cuda.is_available() else 'cpu';
    x, y = x.to(device), y.to(device);
    return x, y;

print(get_batch('train')[0].shape);

class TransformerBlock(torch.nn.Module):
    def __init__(self, embed_size, num_heads):
        super(TransformerBlock, self).__init__();
        self.attn = MultiHeadAttention(embed_size, num_heads);
        self.ff = FeedForward(embed_size);
        self.ln1 = torch.nn.LayerNorm(embed_size);
        self.ln2 = torch.nn.LayerNorm(embed_size);
    def forward(self, x):
        attn_output = self.attn(x);
        x = self.ln1(x + attn_output);
        ff_output = self.ff(x);
        x = self.ln2(x + ff_output);
        return x;

class AttentionHead(torch.nn.Module):
    def __init__(self, embed_size, head_size):
        super(AttentionHead, self).__init__();
        self.key = torch.nn.Linear(embed_size, head_size);
        self.query = torch.nn.Linear(embed_size, head_size);
        self.value = torch.nn.Linear(embed_size, head_size);
    def forward(self, x):
        K = self.key(x);
        Q = self.query(x);
        V = self.value(x);

        scores = Q @ K.transpose(-2, -1) / (K.size(-1) ** 0.5);
        T = x.size(1);
        mask = torch.tril(torch.ones(T, T)).to(x.device);
        scores = scores.masked_fill(mask == 0, float('-inf'));
        attn_weights = torch.softmax(scores, dim=-1);
        attn_output = attn_weights @ V;
        return attn_output;

class MultiHeadAttention(torch.nn.Module):
    def __init__(self, embed_size, num_heads):
        super(MultiHeadAttention, self).__init__();
        head_size = embed_size // num_heads;
        self.heads = torch.nn.ModuleList([AttentionHead(embed_size, head_size) for _ in range(num_heads)]);
        self.linear = torch.nn.Linear(embed_size, embed_size);
    def forward(self, x):
        head_outputs = [head(x) for head in self.heads];
        concat = torch.cat(head_outputs, dim=-1);
        output = self.linear(concat);
        return output;

class FeedForward(torch.nn.Module):
    def __init__(self, embed_size):
        super(FeedForward, self).__init__();
        self.net = torch.nn.Sequential(
            torch.nn.Linear(embed_size, 4*embed_size),
            torch.nn.ReLU(),
            torch.nn.Linear(4*embed_size, embed_size)
        );
    def forward(self, x):
        return self.net(x);


class GPTModel(torch.nn.Module):
    def __init__(self, vocab_size, embed_size, num_heads, num_layers):
        super(GPTModel, self).__init__();
        self.token_embedding = torch.nn.Embedding(vocab_size, embed_size);
        self.position_embedding = torch.nn.Embedding(block_size, embed_size);
        self.layers = torch.nn.ModuleList([TransformerBlock(embed_size, num_heads) for _ in range(num_layers)]);
        self.ln_f = torch.nn.LayerNorm(embed_size);
        self.head = torch.nn.Linear(embed_size, vocab_size);
    def forward(self, x):
        B, T = x.size();
        token_emb = self.token_embedding(x);
        pos = torch.arange(T).to(x.device);
        pos_emb = self.position_embedding(pos)[None, :, :];

        x = token_emb + pos_emb;
        for layer in self.layers:
            x = layer(x);
        x = self.ln_f(x);
        logits = self.head(x);
        return logits;
    def generate(self, x, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            x_cond = x[:, -256:]

            logits = self(x_cond)
            logits = logits[:, -1, :] / temperature

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            x = torch.cat((x, next_token), dim=1)

        return x

device = 'cuda' if torch.cuda.is_available() else 'cpu';
model = GPTModel(vocab_size, embed_size=384, num_heads=8, num_layers=6).to(device);
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4);

train_losses = [];
val_losses = [];
steps = [];
TRAIN = False;
if TRAIN:
    @torch.no_grad()
    def estimate_loss():
        model.eval();
        losses = {};
        for split in ['train', 'val']:
            total_loss = 0;
            for _ in range(10):
                x, y = get_batch(split);
                logits = model(x);
                loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1));
                total_loss += loss.item();
            losses[split] = total_loss / 10;
        model.train();
        return losses;

    max_iters = 2000;
    model.train();
    for iter in range(max_iters):
        x, y = get_batch('train');
        logits = model(x);
        loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1));

        
        optimizer.zero_grad();
        loss.backward();
        optimizer.step();

        if iter % 500 == 0:
            losses = estimate_loss();
            train_losses.append(losses['train']);
            val_losses.append(losses['val']);
            steps.append(iter);

            print(f"Iter {iter},  Loss: {loss.item():.4f}, Val Loss: {losses['val']:.4f}");

    torch.save(model.state_dict(), "gpt_model.pth");
    torch.save(train_losses, "train_losses.pth");
    torch.save(val_losses, "val_losses.pth");
    torch.save(steps, "steps.pth");
else:
    model.load_state_dict(torch.load("gpt_model.pth", map_location=device));
    model.eval();
    prompt = "The birds are dying"
    x = torch.tensor(encode(prompt), dtype=torch.long).unsqueeze(0).to(device);
    generated = model.generate(x, 500, temperature=0.8);
    #print(decode(generated[0].tolist()));

##def count_parameters(model):
  ##  return sum(p.numel() for p in model.parameters() if p.requires_grad)

##print(count_parameters(model))

plt.plot(steps, train_losses, label='Train Loss');
plt.plot(steps, val_losses, label='Validation Loss');
plt.xlabel('Step');
plt.ylabel('Loss');
plt.legend();
plt.show();


print(train_losses)
print(val_losses)
print(steps)


