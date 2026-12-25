import random
import torch
import torch.nn as nn
import torch.optim as optim

random.seed(42)
torch.manual_seed(42)


# 1. THE EXACT SAME 4-ROOM WORLD
class FourRoomsEnv:
    GOALS = [(4, 4), (0, 0), (0, 4), (4, 0)]

    def reset(self, room_id, start_pos=None):
        self.room = room_id
        self.gx, self.gy = self.GOALS[room_id]
        if start_pos is None:
            while True:
                self.x = random.randint(0, 4)
                self.y = random.randint(0, 4)
                if (self.x, self.y) != (self.gx, self.gy):
                    break
        else:
            self.x, self.y = start_pos
        self.steps = 0
        return self._state()

    def _state(self):
        room_id_vec = [1.0 if i == self.room else 0.0 for i in range(4)]
        return [self.x / 4.0, self.y / 4.0] + room_id_vec

    def step(self, action):
        old_dist = abs(self.x - self.gx) + abs(self.y - self.gy)
        nx, ny = self.x, self.y

        if action == 0: ny = min(4, ny + 1)
        elif action == 1: ny = max(0, ny - 1)
        elif action == 2: nx = max(0, nx - 1)
        elif action == 3: nx = min(4, nx + 1)

        self.x, self.y = nx, ny
        self.steps += 1
        new_dist = abs(self.x - self.gx) + abs(self.y - self.gy)

        if (self.x, self.y) == (self.gx, self.gy):
            return self._state(), 5.0, True, False

        reward = 0.2 if new_dist < old_dist else -0.3
        timeout = self.steps >= 15
        return self._state(), reward, False, timeout


# 2. THE EXACT SAME 4,868-PARAMETER BRAIN
def make_brain():
    return nn.Sequential(
        nn.Linear(6, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )


# 3. THE HIPPOCAMPUS (Stores compressed snapshots of only HALF of each room)
class Hippocampus:
    def __init__(self, max_memories=48):
        self.max_memories = max_memories
        self.memories = []  # List of (state_list, learned_q_values)

    def store_room_summary(self, net, env, room_id, samples=12):
        net.eval()
        gx, gy = env.GOALS[room_id]
        all_squares = [(x, y) for x in range(5) for y in range(5) if (x, y) != (gx, gy)]
        chosen = random.sample(all_squares, samples)

        with torch.no_grad():
            for pos in chosen:
                state = env.reset(room_id, start_pos=pos)
                q_snapshot = net(torch.tensor(state, dtype=torch.float32)).detach().clone()
                if len(self.memories) < self.max_memories:
                    self.memories.append((state, q_snapshot))
                else:
                    idx = random.randint(0, self.max_memories - 1)
                    self.memories[idx] = (state, q_snapshot)

    def sample(self, batch_size=16):
        k = min(batch_size, len(self.memories))
        batch = random.sample(self.memories, k)
        states = torch.tensor([m[0] for m in batch], dtype=torch.float32)
        q_targets = torch.stack([m[1] for m in batch])
        return states, q_targets


# 4. EXAM (Tests ALL 24 squares per room, including the 12 never saved in memory)
def evaluate(net, env, room_id):
    net.eval()
    gx, gy = env.GOALS[room_id]
    wins = 0
    with torch.no_grad():
        for x in range(5):
            for y in range(5):
                if (x, y) == (gx, gy):
                    continue
                state = env.reset(room_id, start_pos=(x, y))
                for _ in range(12):
                    q_vals = net(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())
                    state, _, reached_goal, _ = env.step(action)
                    if reached_goal:
                        wins += 1
                        break
    return (wins / 24.0) * 100.0


# 5. CONTINUAL LEARNING LOOP (New Room + Hippocampus Recall)
def train_room_cl(net, target_net, optimizer, env, hippocampus, room_id, episodes=250):
    net.train()
    buffer = []
    total_steps = 0

    for ep in range(episodes):
        state = env.reset(room_id)
        eps = max(0.1, 1.0 - ep / 180.0)
        done = False

        while not done:
            if random.random() < eps:
                action = random.randint(0, 3)
            else:
                with torch.no_grad():
                    q_vals = net(torch.tensor(state, dtype=torch.float32))
                    action = int(torch.argmax(q_vals).item())

            next_state, reward, reached_goal, timeout = env.step(action)
            done = reached_goal or timeout

            buffer.append((state, action, reward, next_state, float(reached_goal)))
            if len(buffer) > 2000:
                buffer.pop(0)

            state = next_state
            total_steps += 1

            if len(buffer) >= 64 and total_steps % 2 == 0:
                batch = random.sample(buffer, 32)
                s, a, r, ns, g = zip(*batch)

                s_t = torch.tensor(s, dtype=torch.float32)
                a_t = torch.tensor(a, dtype=torch.long).unsqueeze(1)
                r_t = torch.tensor(r, dtype=torch.float32)
                ns_t = torch.tensor(ns, dtype=torch.float32)
                g_t = torch.tensor(g, dtype=torch.float32)

                q_pred = net(s_t).gather(1, a_t).squeeze(1)
                with torch.no_grad():
                    q_next = target_net(ns_t).max(1).values
                    q_target = r_t + 0.9 * q_next * (1.0 - g_t)

                new_loss = nn.functional.mse_loss(q_pred, q_target)

                # Recall past rooms while learning the new one
                if len(hippocampus.memories) > 0:
                    mem_s, mem_q = hippocampus.sample(16)
                    replay_loss = nn.functional.mse_loss(net(mem_s), mem_q)
                    loss = new_loss + 2.0 * replay_loss
                else:
                    loss = new_loss

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if total_steps % 50 == 0:
                target_net.load_state_dict(net.state_dict())

    target_net.load_state_dict(net.state_dict())


# 6. OFFLINE "SLEEP" CONSOLIDATION
def sleep_consolidate(net, target_net, optimizer, hippocampus, cycles=80):
    if len(hippocampus.memories) == 0:
        return
    net.train()
    for _ in range(cycles):
        mem_s, mem_q = hippocampus.sample(24)
        loss = nn.functional.mse_loss(net(mem_s), mem_q)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    target_net.load_state_dict(net.state_dict())


# 7. RUN THE CONTINUAL TEST
env = FourRoomsEnv()
brain = make_brain()
target_brain = make_brain()
target_brain.load_state_dict(brain.state_dict())
optimizer = optim.Adam(brain.parameters(), lr=1e-3)
hippocampus = Hippocampus(max_memories=48)

scores = []

print("Training sequentially on 4 rooms WITH Hippocampus + Sleep...\n")
for room in range(4):
    train_room_cl(brain, target_brain, optimizer, env, hippocampus, room)
    hippocampus.store_room_summary(brain, env, room, samples=12)
    sleep_consolidate(brain, target_brain, optimizer, hippocampus)

    row = [evaluate(brain, env, r) for r in range(4)]
    scores.append(row)
    formatted = " | ".join(f"Room {r}: {row[r]:5.1f}%" for r in range(4))
    print(f"After Room {room} -> {formatted}")

bwt = sum(scores[3][i] - scores[i][i] for i in range(3)) / 3.0
final_avg = sum(scores[3]) / 4.0

print(f"\nFinal Average Accuracy: {final_avg:.1f}%  (Baseline was 29.2%)")
print(f"Backward Transfer (BWT): {bwt:+.1f}%  (Baseline was -94.4%)")
print(f"Total memories stored: {len(hippocampus.memories)} snapshots")