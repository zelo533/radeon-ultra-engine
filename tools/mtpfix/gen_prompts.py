#!/usr/bin/env python3
"""gen_prompts.py: prompts that make the model think (reasoning effort high): reasoning about code, mathematics, planning,
analysis and multi-turn chats. One JSON object per line:
  {"id", "seq", "group", "kind", "effort", "max_tokens", "messages", "heldout": 0|1}
`group` is the unit of the split: every request of one topic lands on the same side, so held-out text comes from prompts the
fit never saw. The split is by a hash of the group name (about 25 % held out), the same on every machine.

  gen_prompts.py --out prompts.jsonl [--max-tokens 900]
"""
import argparse, hashlib, json

CODE = [
    "why a Python function that builds a list of lambdas in a loop returns the same value from every lambda, and how to fix it three different ways",
    "what is wrong with double-checked locking in C++ before C++11 and how std::atomic repairs it",
    "how a B-tree keeps its height small and what happens to the keys on a node split",
    "why a recursive Fibonacci with memoisation is linear, and how the call stack looks for fib(6)",
    "how a hash table with open addressing behaves when 90 percent full, and why deletion needs tombstones",
    "the difference between a mutex and a semaphore, with a concrete deadlock example and its fix",
    "how a garbage collector with generations decides which objects to move, and what a write barrier is for",
    "why integer overflow in a binary search midpoint calculation is a bug and what the safe form is",
    "how TCP slow start and congestion avoidance interact when a packet is lost",
    "what a closure captures in JavaScript when a var is declared in a for loop, compared with let",
    "how Rust's borrow checker rejects two mutable references and what a lifetime annotation says",
    "why quicksort has quadratic worst case on sorted input with a naive pivot and how median of three helps",
    "how a database index on (a, b) is used by a query that filters on b only",
    "the steps of a two-phase commit and what happens if the coordinator dies after the prepare phase",
    "how a copy-on-write filesystem makes snapshots cheap, and what it costs on heavy random writes",
    "why floating point addition is not associative, with a three-number example and what Kahan summation does",
    "how an LRU cache implemented with a hash map and a doubly linked list handles a get on the oldest entry",
    "how the Python GIL affects a CPU bound thread pool and what alternatives exist",
    "how consistent hashing limits the keys that move when a node joins the ring",
    "what happens in the kernel between a process calling read() on a socket and getting its data back",
    "how a regular expression engine with backtracking can take exponential time on (a+)+b",
    "what a memory barrier does on a weakly ordered CPU and why a spinlock needs one on release",
    "how a skip list achieves logarithmic search with randomisation, and its expected space",
    "how a Bloom filter's false positive rate follows from the number of bits and hash functions",
    "the difference between optimistic and pessimistic concurrency control, with a bank transfer example",
    "how git stores a commit, a tree and a blob and why renames are not stored",
    "why a SQL query with LEFT JOIN and a WHERE on the right table's column behaves like an inner join",
    "how a trie compresses into a radix tree and what the lookup cost is",
    "how the Raft leader election works when two candidates start at the same time",
    "how a Python generator suspends and resumes, and what happens to local variables in between",
    "why a C++ virtual call costs more than a normal call and when the compiler can devirtualise it",
    "how an interpreter's bytecode dispatch loop can be made faster with computed goto",
    "how a rate limiter with a sliding window log differs from a token bucket in memory and accuracy",
    "what a deadlock detector does with a wait-for graph and how it picks a victim",
    "how a debouncer differs from a throttler in a UI event handler",
    "what happens when a Go channel is closed while a goroutine is blocked sending on it",
    "how memory alignment and struct padding change the size of a C struct with a char, an int and a double",
    "why string concatenation in a loop is quadratic in some languages and what the fix is",
    "how a cache stampede happens and three ways to prevent it",
    "how a compiler performs constant folding and dead code elimination on a small function",
]
MATH = [
    "how many ways there are to tile a 2 by 10 board with 1 by 2 dominoes, and why the count follows the Fibonacci numbers",
    "the sum of the first 100 odd numbers and a proof by induction that the sum of the first n odd numbers is n squared",
    "the probability that two people in a room of 30 share a birthday, and why it is so large",
    "whether the square root of 2 is rational, with the classical proof by contradiction",
    "how to compute 7 to the power 222 modulo 13 by hand using Fermat's little theorem",
    "the expected number of rolls of a fair die until the first six, derived two ways",
    "a farmer has 100 meters of fence and wants the largest rectangular area against a wall; find the dimensions",
    "how many trailing zeros 100 factorial has and why only factors of five matter",
    "the number of paths from the corner to the opposite corner of a 6 by 6 grid moving right or up, and the closed form",
    "the derivative of x to the x, derived with logarithmic differentiation, and its value at x equal to 2",
    "how to prove that there are infinitely many primes, and what goes wrong if you multiply the first n primes and add one",
    "the eigenvalues and eigenvectors of the matrix with rows (2, 1) and (1, 2), and what they say about the transformation",
    "the probability of getting exactly 3 heads in 5 flips of a coin with heads probability 0.6",
    "how to sum the series 1/2 + 1/4 + 1/8 and more generally a geometric series, and when it converges",
    "the area under y equal to sin x between 0 and pi, and how it relates to the average value of sine",
    "a two-train problem: one leaves at 60 km/h, another leaves 2 hours later at 90 km/h, when does the second catch up",
    "how many distinct arrangements the letters of MISSISSIPPI have and how the repeated letters are accounted for",
    "the Monty Hall problem: why switching wins two thirds of the time, checked by enumerating the cases",
    "the greatest common divisor of 1071 and 462 using the Euclidean algorithm and the Bezout coefficients",
    "how to solve the recurrence a(n) = 2a(n-1) + 3 with a(0) = 1 in closed form",
    "the expected value and variance of the sum of two independent fair dice",
    "how compound interest grows 5000 at 4 percent for 10 years, monthly versus yearly compounding",
    "a proof that the sum of the angles of a triangle is 180 degrees using parallel lines",
    "the number of subsets of a set with 10 elements that have an even size, and why it is half of all subsets",
    "the integral of x times e to the x by parts and a check by differentiating the result",
    "how many 4 digit numbers have digits that strictly increase from left to right",
    "the probability that a random permutation of 5 elements has no fixed point, and the derangement formula",
    "the volume of a cone as one third of the cylinder, shown with a slicing argument",
    "how to convert 0.363636... to a fraction and why repeating decimals are rational",
    "a pigeonhole argument that among any 5 integers two have a difference divisible by 4",
    "the determinant of a 3 by 3 matrix by cofactor expansion, with a numeric example and its meaning for invertibility",
    "how binary search needs at most 20 comparisons for a million sorted elements, derived from the logarithm",
    "the harmonic series diverges: the grouping argument and an estimate of how many terms exceed 10",
    "the variance of a binomial distribution derived from the sum of independent Bernoulli variables",
    "the number of ways to make change for one dollar with coins of 1, 5, 10 and 25 cents, by dynamic programming",
    "a check that 2 to the 10 is close to 10 to the 3 and the resulting rule that ten bits are about three digits",
    "the equation of the line through (1, 2) and (4, 8) and its intersection with the circle of radius 5 about the origin",
    "what the Central Limit Theorem says about the mean of 100 dice rolls and the range expected 95 percent of the time",
    "how to solve a system of three linear equations by Gaussian elimination with a worked example",
    "the number of edges in a complete graph with 12 vertices and a proof that a tree with n vertices has n minus one edges",
]
PLAN = [
    "a weekend trip for four people to a mountain town with a budget of 800 dollars, covering travel, lodging and food",
    "a six month plan to learn the basics of linear algebra while working full time, with weekly goals",
    "migrating a small web shop from a single server to two servers with no downtime, in ordered steps",
    "organising a school fundraiser dinner for 80 guests, including the tasks, the timeline and the risks",
    "a training plan for a first 10 km run, over 8 weeks, for someone who currently walks 3 km",
    "a plan to reduce the monthly cloud bill of a small startup by 30 percent without hurting reliability",
    "moving an apartment across the city in one day with three helpers and one van, as a schedule",
    "a rollout plan for a new feature flagged to 1, 10, 50 and 100 percent of users, with the metrics to watch",
    "a study schedule for three exams in two weeks with different difficulty, and how to split the hours",
    "setting up a home network with a router, two access points and a file server, in the right order",
    "a seven day meal plan for a vegetarian who needs 120 grams of protein a day, with a shopping list",
    "a hiring process for a senior backend engineer: stages, what each stage tests, and the pitfalls",
    "an incident response plan for a database that fills its disk at 2 a.m., as a numbered checklist",
    "a plan to write a 60 page thesis in 10 weeks, with milestones and buffers",
    "a gardening plan for a small vegetable bed in spring: what to plant in which order and why",
    "scheduling the shifts of five employees over a week so that two are always present from 9 to 17",
    "a refactoring plan for a 5000 line function, in small safe steps with tests at each step",
    "a plan to learn to play a song on guitar in 30 days practising 20 minutes per day",
    "organising a code review process for a team of eight that keeps reviews under a day",
    "a packing and logistics plan for a two week camping trip with two children",
    "an approach to splitting a monolith into services, choosing the first service to extract and why",
    "a budget plan for a household with an income of 4200 a month, fixed costs and a savings goal",
    "a launch checklist for a small mobile app, from testing to store review to the first week of support",
    "a disaster recovery plan for a small office: backups, restore tests and who does what",
    "a plan for a 3 day workshop for 20 people, with sessions, breaks and materials",
]
ANALYSIS = [
    "the trade-offs between SQL and document databases for an application that stores user profiles and orders",
    "why the Roman Empire's western half fell while the eastern half lasted another thousand years, weighing the main explanations",
    "the strengths and weaknesses of remote work for a software team, with evidence you would want to see",
    "whether a company should build or buy an authentication system, and the factors that decide it",
    "how inflation affects savers, borrowers and wages differently, with a simple numeric example",
    "the main arguments for and against a four day work week, and which are best supported",
    "how a heat pump works and why it can deliver more heat than the electricity it uses",
    "the causes of the 2008 financial crisis in order of importance, and why each mattered",
    "comparing three sorting algorithms for a nearly sorted array of a million records, and which to pick",
    "why vaccines need boosters for some diseases and not others, in terms of immune memory",
    "what makes a good API design: consistency, errors, versioning, with examples of bad choices",
    "the pros and cons of microservices for a team of five engineers",
    "why the sky is blue and sunsets are red, in terms of scattering, including what changes at altitude",
    "an assessment of whether a startup with 12 months of cash and 8 percent monthly growth should raise money now",
    "how a bill becomes law in a bicameral legislature and where it most often dies",
    "why batteries lose capacity over time and what charging habits slow it down",
    "how to read a balance sheet: what the three main sections show and which ratios matter for solvency",
    "the evidence for and against the claim that breakfast is the most important meal",
    "the differences between TCP and UDP and which one a multiplayer game and a file transfer should use",
    "how the tides work, including why there are two a day and why springs and neaps happen",
    "the risks and benefits of automatic dependency updates in a production codebase",
    "why some programming languages use garbage collection and others manual memory management, and what each costs",
    "what limits the range of an electric car in winter and what engineers can do about it",
    "how to evaluate a claim that a new drug reduces risk by 50 percent, and what absolute risk adds",
    "the effects of a minimum wage increase on employment, as economists debate it",
]
MULTI = [
    ("a recursive descent parser", "Write a small recursive descent parser in Python for expressions with + and *.", "Now explain why the grammar has to be rewritten to avoid left recursion, and show the rewritten grammar."),
    ("a fridge that is too warm", "My fridge keeps food at 9 degrees Celsius instead of 4. What could be wrong?", "I checked the door seal and it is fine. The back is warm and the compressor runs all the time. What next?"),
    ("a slow SQL query", "A query joining orders and customers takes 12 seconds on a table of 3 million rows. How do I find out why?", "The plan shows a sequential scan on orders. There is an index on customer_id but it is not used. Why might that be?"),
    ("buying a used car", "I am looking at a 2014 sedan with 130000 km for 7500 dollars. What should I check before buying?", "The seller says the timing belt was changed at 60000 km. How worried should I be about that?"),
    ("a git rebase gone wrong", "I rebased my branch and now I have lost three commits. How do I get them back?", "I found them in the reflog. What is the cleanest way to put them back on my branch without a mess?"),
    ("learning chess endgames", "What are the first king and pawn endgames I should learn as a beginner?", "Explain the opposition concept again with a concrete position on the board."),
    ("a sourdough starter", "My sourdough starter has a layer of liquid on top and smells like nail polish. Is it dead?", "I fed it and it doubled in 6 hours. When can I bake with it and how much should I use?"),
    ("a memory leak", "My Node.js service's memory grows by 50 MB per hour. How do I find the leak?", "The heap snapshot shows thousands of retained closures from an event listener. How do I fix that pattern?"),
    ("a loan decision", "Should I pay off a 6 percent student loan early or invest the money?", "Say my investments return 7 percent on average but with big swings. Does the answer change if I am 5 years from needing the money?"),
    ("a translation", "How would you translate the English idiom 'it's raining cats and dogs' into German and Spanish, and do those languages have similar sayings?", "What is the origin of the German one, if it is known, and is it still used by young people?"),
    ("a physics homework", "A ball is thrown upward at 20 m/s. When does it reach the top and how high is that?", "Now include air resistance proportional to velocity. How does the equation of motion change and can it be solved by hand?"),
    ("a spreadsheet formula", "How do I sum a column in a spreadsheet only for rows where another column says 'paid' and the date is in March?", "Now do the same but count unique customers instead of summing amounts."),
    ("a first marathon", "I want to run a marathon in 6 months and can run 5 km now. Is that realistic?", "I get shin pain after 8 km. Should I keep training through it?"),
    ("a dns problem", "My website works from my phone but not from my laptop on the same wifi. What are the likely causes?", "nslookup gives different answers on the two devices. What does that tell me and what do I change?"),
    ("a board game design", "I want to design a two player card game about trading spices. How should I start?", "Playtests show the first player always wins. How do I rebalance without changing the core rules?"),
    ("a kubernetes crash loop", "A pod is in CrashLoopBackOff right after deploying. What do I check first?", "The logs say 'permission denied' when writing to /data. What are the options to fix it safely?"),
    ("an essay structure", "How should I structure a 1500 word essay arguing that cities should ban cars from their centers?", "Write the opening paragraph and explain why you chose that hook."),
    ("a statistics question", "What is the difference between a confidence interval and a credible interval?", "Show with a coin that landed heads 7 times out of 10 how both would be computed."),
    ("a solar panel", "Is a 5 kW rooftop solar system worth it for a household that uses 600 kWh a month at 15 cents per kWh?", "What changes if net metering is replaced by a lower buyback rate of 5 cents?"),
    ("a unit test strategy", "How should I test a function that calls a third party payment API?", "How do I keep the fake in sync with the real API so tests do not lie to me?"),
    ("a bread machine", "My bread from a bread machine is dense and has a collapsed top. What is wrong?", "I use 500 g of flour, 350 ml water and 7 g yeast. Which of those would you change?"),
    ("a python packaging question", "How do I structure a Python package with a command line entry point and tests?", "Now how do I publish it so people can pip install it, and what should I know about versioning?"),
    ("a language learning plan", "I know basic Spanish and want to reach conversational level in a year. How should I study?", "How many hours a week do I realistically need and how do I measure progress?"),
    ("a noisy neighbor", "How do I approach a neighbor about noise from their evening music without starting a feud?", "They got defensive. What do I do next, and when is it time to involve the landlord?"),
    ("a data cleaning task", "I have a CSV where dates are written in three different formats. How do I clean them in pandas?", "Some dates are ambiguous like 03/04/2021. How do I decide which format applies row by row?"),
]


def hold(group):
    return 1 if int(hashlib.sha1(group.encode()).hexdigest(), 16) % 4 == 0 else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=900)
    args = ap.parse_args()
    rows = []

    def add(kind, group, messages):
        rows.append({"id": f"{kind}-{len(rows):03d}", "seq": len(rows), "group": f"{kind}:{group}", "kind": kind, "effort": "high",
                     "max_tokens": args.max_tokens, "messages": messages, "heldout": hold(f"{kind}:{group}")})

    for t in CODE:
        add("code", t[:40], [{"role": "user", "content": f"Think it through carefully, then explain: {t}."}])
    for t in MATH:
        add("math", t[:40], [{"role": "user", "content": f"Work this out step by step and check the result: {t}."}])
    for t in PLAN:
        add("plan", t[:40], [{"role": "user", "content": f"Make a plan: {t}. Think about the constraints and the order of the steps before answering."}])
    for t in ANALYSIS:
        add("analysis", t[:40], [{"role": "user", "content": f"Analyse {t}. Weigh the considerations before you give a conclusion."}])
    for g, a, b in MULTI:
        add("multi", g, [{"role": "user", "content": a},
                         {"role": "assistant", "content": "Here is a short first answer. Tell me which part you want me to go deeper on."},
                         {"role": "user", "content": b}])
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    held = sum(r["heldout"] for r in rows)
    print(f"{len(rows)} prompts, {held} held out, {len(rows) - held} for the fit")


if __name__ == "__main__":
    main()
