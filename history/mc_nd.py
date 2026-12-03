import time
import numpy as np
import matplotlib.pyplot as plt


start_time = time.perf_counter()

RAND_N = 10000
SIM_N = 100
n = 5

rng = np.random.default_rng()

avg_list = []

for _ in range(SIM_N):
    num_list = rng.uniform(0.0, 1.0, RAND_N)

    square_list = [
        sum(x**2 for x in num_list[i:i+n])
        for i in range(0, len(num_list), n)
    ]

    bin_list = (np.array(square_list) < 1.0).astype(int)

    current_avg = bin_list.mean()

    avg_list.append(current_avg)

avg_list = np.array(avg_list)
final_avg = avg_list.mean()
final_std_dev = avg_list.std()

print(f"Final Average of Averages: {final_avg}")
print(f"Standard Deviation: {final_std_dev}")

end_time = time.perf_counter()
print(f"Runtime: {end_time - start_time:.4f} seconds")