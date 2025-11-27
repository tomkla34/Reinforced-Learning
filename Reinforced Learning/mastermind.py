import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np


COLOR_LIST = {0: "blue", 1: "red", 2: "green", 3: "yellow"} 
COLOR_LIST_FEEDBACK = {1: "black", 0: "white"}

class MastermindEngine():
    def __init__(self, num_colors: int = 4, code_length: int = 4, num_tries: int = 10, num_input_guesses: int = 2):
        self.num_colors = num_colors
        self.code_length = code_length
        self.num_tries = num_tries
        self.coords_master_box = (0, num_tries + 1)
        self.coords_player_box = (0, 0)
        self.coords_feedback_box = (code_length * 1.5, 0)
        self.num_input_guesses = num_input_guesses

        self.master_code = torch.randint(0, self.num_colors, (self.code_length,))
        self.player_code = torch.zeros((self.num_tries, self.code_length), dtype=int) - 1
        self.feedback_code = torch.zeros((self.num_tries, self.code_length), dtype=int) - 1
        self.step_counter = 0


    def get_feedback(self, master_code: torch.Tensor, new_guess: torch.Tensor) -> torch.Tensor:
        master = master_code.to(torch.int64)
        guess = new_guess.to(torch.int64)

        black_mask = (master == guess)
        num_perfect = int(black_mask.sum().item())

        master_rem = master[~black_mask]
        guess_rem = guess[~black_mask]

        colors = torch.unique(torch.cat([master_rem, guess_rem]))
        colors = colors[colors != -1]

        num_color_matches = 0
        for c in colors:
            count_master = int((master_rem == c).sum().item())
            count_guess  = int((guess_rem == c).sum().item())
            num_color_matches += min(count_master, count_guess)

        num_good = num_color_matches

        feedback = torch.full_like(master, -1)

        idx = 0
        for _ in range(num_perfect):
            feedback[idx] = 1
            idx += 1

        for _ in range(num_good):
            if idx >= feedback.numel():
                break
            feedback[idx] = 0
            idx += 1

        return feedback


    def plot_game(self):
        spacing_x = 1.5          # horizontal spacing between pegs
        spacing_y = 1          # vertical spacing between guess rows
        player_dot_size = 300
        master_dot_size = 500
        feedback_dot_size = 120
        feedback_dot_spacing = 0.45 

        # create / clear figure
        fig, ax = plt.subplots(figsize=(8, 9))
        ax.cla()

        # --- plot master code (single row) ---
        mx0, my0 = self.coords_master_box
        master_len = self.master_code.shape[0]
        for j, v in enumerate(self.master_code):
            if int(v) == -1:
                continue
            x = mx0 + j * spacing_x
            y = my0
            color = COLOR_LIST.get(int(v), "gray")
            ax.scatter(x, y, s=master_dot_size, c=color, edgecolors='k', zorder=5)

        # # --- plot player guesses (grid: rows = attempts, cols = pegs) ---
        px0, py0 = self.coords_player_box
        n_rows, n_cols = self.player_code.shape
        for i in range(n_rows):
            for j in range(n_cols):
                v = int(self.player_code[i, j])
                if v == -1:
                    continue
                x = px0 + j * spacing_x
                y = py0 + i * spacing_y
                color = COLOR_LIST.get(v, "gray")
                ax.scatter(x, y, s=player_dot_size, c=color, edgecolors='k', zorder=3)

        # --- plot feedback pegs to the right of each guess row ---
        px0, py0 = self.coords_feedback_box
        n_rows, n_cols = self.feedback_code.shape
        for i in range(n_rows):
            for j in range(n_cols):
                v = int(self.feedback_code[i, j])
                if v == -1:
                    continue
                x = px0 + j * feedback_dot_spacing
                y = py0 + i * spacing_y
                color = COLOR_LIST_FEEDBACK.get(v, "gray")
                ax.scatter(x, y, s=feedback_dot_size, c=color, edgecolors='k', zorder=3)

        ax.set_aspect('equal')
        # compute limits that include master box, player area and feedback area
        ax.set_xlim(-1, 8)
        ax.set_ylim(-1, 12)
        ax.axis('off')
        plt.grid()
        plt.show()


    def step(self, model: nn.Module = None):
        while self.step_counter < self.num_input_guesses:
            new_guess = torch.randint(0, self.num_colors, (self.code_length,))
            new_feedback = self.get_feedback(self.master_code, new_guess)
            self.player_code[self.step_counter,:] = new_guess
            self.feedback_code[self.step_counter,:] = new_feedback
            self.step_counter += 1

        model_input_1 = self.player_code[self.step_counter-self.num_input_guesses:self.step_counter, :]
        model_input_2 = self.feedback_code[self.step_counter-self.num_input_guesses:self.step_counter, :]
        model_input = torch.concat((model_input_1, model_input_2), dim=1)

        logits = model(model_input.unsqueeze(dim=0))
        probs = torch.softmax(logits, dim=1)
        new_guess = torch.argmax(probs, dim=2).squeeze()

        new_feedback = self.get_feedback(self.master_code, new_guess)
        self.player_code[self.step_counter,:] = new_guess
        self.feedback_code[self.step_counter,:] = new_feedback

        self.step_counter += 1

        game_over = False
        if torch.sum(new_feedback) == self.code_length or self.step_counter == self.num_tries:
            game_over = True

        reward = 0.
        if torch.sum(new_feedback) == self.code_length:     # won
            reward += 10.
        else:
            reward += -1
            for r in new_feedback:
                if r == 1:
                    reward += 1
                elif r == 0:
                    reward += 0.3

        return reward, game_over
            
    

    def reset(self):
        self.master_code = torch.randint(0, self.num_colors, (self.code_length,))
        self.player_code = torch.zeros((self.num_tries, self.code_length), dtype=int) - 1
        self.feedback_code = torch.zeros((self.num_tries, self.code_length), dtype=int) - 1
        self.step_counter = 0


if __name__ == "__main__": 
    game = MastermindEngine()
    game.step()
