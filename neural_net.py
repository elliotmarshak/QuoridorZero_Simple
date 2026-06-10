"""Policy/value network for Quoridor. Same residual+SE design as Connect4Zero,
sized smaller (9x9 board, 7 planes, 140 actions) so it trains fast.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from game import ACTION_SIZE, BOARD_SIZE, NUM_PLANES

# Board is square 9x9.
ROWS = BOARD_SIZE
COLS = BOARD_SIZE


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SEModule(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        b, c, _, _ = x.shape
        s = x.mean(dim=(2, 3))
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.view(b, c, 1, 1)


class ResBlock(nn.Module):
    def __init__(self, channels: int, use_se: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(channels)
        self.se    = SEModule(channels) if use_se else None

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.se is not None:
            x = self.se(x)
        return F.relu(x + residual)


class PolicyValueNet(nn.Module):
    def __init__(self, channels: int = 96, num_res_blocks: int = 6,
                 use_se: bool = True):
        super().__init__()
        self.channels       = channels
        self.num_res_blocks = num_res_blocks
        self.use_se         = use_se

        self.input_conv = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.res_tower = nn.Sequential(
            *[ResBlock(channels, use_se=use_se) for _ in range(num_res_blocks)]
        )

        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
        )
        self.policy_fc = nn.Linear(2 * ROWS * COLS, ACTION_SIZE)

        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(ROWS * COLS, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.input_conv(x)
        x = self.res_tower(x)

        p = self.policy_conv(x).flatten(1)
        p = self.policy_fc(p)

        v = self.value_conv(x).flatten(1)
        v = self.value_fc(v).squeeze(-1)
        return p, v

    def predict(self, encoded: np.ndarray) -> tuple[np.ndarray, float]:
        device = next(self.parameters()).device
        tensor = torch.from_numpy(encoded).unsqueeze(0).to(device)
        self.eval()
        with torch.no_grad():
            logits, value = self(tensor)
            policy = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            return policy, value.item()


def boards_to_tensor(boards: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(boards, axis=0))


class Trainer:
    def __init__(self, net: PolicyValueNet, lr: float = 1e-3, l2: float = 1e-4):
        self.net    = net
        self.device = next(net.parameters()).device
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=lr, weight_decay=l2
        )

    def train_step(self, boards, target_policies, target_values):
        self.net.train()
        x  = boards_to_tensor(boards).to(self.device)
        pi = torch.tensor(np.array(target_policies),
                          dtype=torch.float32).to(self.device)
        z  = torch.tensor(target_values,
                          dtype=torch.float32).to(self.device)

        logits, v = self.net(x)
        policy_loss = -(pi * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
        value_loss  = F.mse_loss(v, z)
        loss        = policy_loss + value_loss

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item(), policy_loss.item(), value_loss.item()

    def train_epoch(self, examples, batch_size: int = 256, epochs: int = 4):
        boards, policies, values = zip(*examples)
        for epoch in range(epochs):
            idx      = np.random.permutation(len(boards))
            tot_loss = tot_p = tot_v = 0.0
            batches  = 0
            for start in range(0, len(idx), batch_size):
                batch = idx[start:start + batch_size]
                loss, ploss, vloss = self.train_step(
                    [boards[i]   for i in batch],
                    [policies[i] for i in batch],
                    [values[i]   for i in batch],
                )
                tot_loss += loss
                tot_p    += ploss
                tot_v    += vloss
                batches  += 1
            print(f"  Epoch {epoch+1}/{epochs}  "
                  f"loss={tot_loss/batches:.4f}  "
                  f"policy={tot_p/batches:.4f}  "
                  f"value={tot_v/batches:.4f}")
