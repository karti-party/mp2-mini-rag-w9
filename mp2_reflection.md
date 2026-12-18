# MP2 Reflection

I made 4 different chunking attempts.

- A. Sentence chunking, 175 chars., section titles embedded
- B. Paragraph chunking (sections divided by headings), 350 chars, section titles embedded
- C. Paragraph chunking (sections divided by headings), 600 char section titles not embedded
- D. Paragraph chunking (sections divided by headings), 600 chars, section titles embedded

## What worked

The best performance came from C approach, which is the .py file I submitted. While all approaches work on source match, facts matches show real differences.

Since we're limited to k=3, at 350 chars not all the needed right chunks would make it into the selection. 600 chars simplifies the search. On a hunch I had also decided to remove section titles from embeddings, because I thought they might be pulling the search in the wrong direction. The hunch was validated, discussed in Surprise section.

## What didn't work

My very first attempt had been to try sentence chunking, just to see what happens if I went extremely low compared to the suggested 500 char simple chunking in suggestions. But that failed even on just q1 and 2. The simple problem there is k=3 limit, since in the simplest version we can't force variety in chunk selection. That curiosity let me know directly smaller chunk size would be an interesting challenge to try, which I mention next section.

## What I'd change

I'd spend more time trying a smaller chunk size than 600 without section headings and try to up the k number to 5 or 6. My theory is allowing more precise chunking with higher number of chunks should return higher facts counts. Another small thing I might try is stricter system prompt framing, in C it still had gone outside excerpts despite clear boundaries set in default system prompt.

## One surprise

The facts match was 11/22 (actually 12/22) vs 15/22 on section headings vs no section headings in chunks. I had decided to move those on a hunch, but it was merely a trial and error test. I was still actually expecting the move from 350 to 600 chars to be contributing the actual change. My learning is that if the question words match the headings then it can muddy the search, so I think section headings are best kept out.

Attempt D does show that removing section headings does bring obvious improvements. C outperforms D and the difference is headings. And D outperforms B on simple char jump from 350 to 600 (B only has q1 and q2 data but the difference is visible). So both the char jump and the section heading removal seem roughly equally contributive, which I didn't expect.

There is a misread by the model in D, so q1 is actually 1/5 on facts instead of 0/5 as in the data (making 11/22 actually 12/22 for D).

I've put the data in mp2_experiments.md for reference.
