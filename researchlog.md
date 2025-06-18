## Research Log
### Phase 1 — Adapting Existing Infrastructures
My development process began by adapting the nanoGPT exercises from Week Five and reformatting the code to work with character-specific dialogue data instead of raw Shakespeare text. I found [lots of resources online](https://en.uesp.net/wiki/Oblivion:Generic_Dialogue) for creating my own 'dataset' using real exercepts from Oblivion's Radiant AI dialogue system. At this point, I didn't know what I was getting myself into, and I just wanted to try reformatting these small dialogue samples as training sequences to feed into the same nanoGPT model from our homework exercises. I kept things
very simple and only included two bits of data pertaining to the class of the character speaking as well as their accompanying dialogue.

https://git.arts.ac.uk/22045633/ml-submission/assets/956/c740114f-b46f-4c14-9f65-54bf7e982af9

The results, whilst being a garbled mess, were still very interesting! The model did essentially 'learn' _something_ over the course of its training epochs, at least to some degree — the training loss value started at 4.3 and steadily decreased to around 0.84. 

<img src="https://git.arts.ac.uk/22045633/ml-submission/assets/956/41671069-d82a-4128-9b24-fe3a8ce1c032" width=500>


<img src="https://git.arts.ac.uk/22045633/ml-submission/assets/956/1f777e63-3a41-42eb-97f6-3246decb454e" width=500>



I think the most promising takeaway from this initial experiment reveals itself in the linguistic patterns of the Imperial Guard character — although completely incoherent, its underlying structure does _feel_ different and more methodical to other character profiles, e.g., the babbling produced by the more inquisitive Mage dialogue. I can't explain it but it does!

Similarly, I found it interesting how my model seemed to interpret these preliminary distinctions in speech patterns based on very little training data.

