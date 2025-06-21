# Architectures of the Uncanny: A Comparative Analysis of Sequence Models in NPC Dialogue Generation

![funny NPC](https://git.arts.ac.uk/22045633/ml-submission/assets/956/920efc64-acef-4dbc-9876-f8cc1b78c40e)

### Introduction 

My research investigates a peculiar phenomenon familiar to anyone who has engaged in conversation with the various NPCs inside _The Elder Scrolls IV: Oblivion_  —
the unsettling experience of interacting with artificially constructed minds that feel simultaneously 'intelligent' yet completely strange and unfamiliar. Whilst machine learning applications in game design typically strive to minimize this _uncanny valley_ effect, I am drawn to exploring how different AI architectures deliberately construct this eerie sense of artificial consciousness, particularly in the context of NPC dialogue generation systems. My central research question examines whether differences in machine learning architectures (specifically how Transformers vs. RNNs process and generate language) manifest as perceivably different forms of artificial personalities that players can intuitively sense through conversational interaction.

As an English grad, I've always been fascinated by the differences between natural and constructed languages. This interest has naturally extended itself into the immersive worlds of my favourite video games and the generative systems that bring them into existence. I remember spending hours in the villages of Cyrodiil, not even completing major questlines, choosing instead to follow random NPCs and observe them as they go about their daily routines. What struck me then (and continues to strike me today) is how often these aimless wanderings were rewarded with strange, subtle moments of narrative insight. You can follow random townspeople and catch them cheating on their spouses, you can follow groups of Skooma addicts on their monthly pilgrimmage to the city of Bravil so they can link up to do Skooma with other addicts, you can catch NPCs stealing from other people if their Responsibility level is low enough...you get the idea. There's no point, really, for all of these random events to be taking place in the background of the game's storyline, but they _do_, and as a child it always made me wonder what else these NPCs were up to that I didn't know about. And I think that's what made the game so immersive for me when I was younger and why I'm still so obsessed with it today.

There’s something undeniably uncanny about the way _Oblivion_’s Radiant AI system tried (and often failed) to simulate authentic human behaviour. But there's something even uncannier about being nostalgic for that sense of strangeness, especially when you remember that this game isn't that old. The NPCs didn’t _feel_ realistic, but they felt eerily artificial in a way that gave the world a distinct sense of magic, one that’s hard to find in the hyper-realistic titles of today. It feels strange to yearn for an experience so recent in my own memory — especially for something like _Oblivion_'s NPC interactions, which were often criticized for feeling hollow and wooden. But that clunky awkwardness is exactly what made them so memorable to me (and lots of others!) I think it reveals something important about the emotional resonance of early artificial intelligence development, and it also reflects how quickly AI has evolved alongside the gaming industry's relentless advancement towards complete, lifelike fidelity (which I oppose with a burning, fiery passion). 

With this project, I yearned to return to this unsettling, in-between space — where NPCs once lacked the hardware specifications to live their lives with full, autonomous freedom ... but in their behavioural shortcomings, they still managed to evoke something unexpectedly _human_. The alien-like strangeness I feel when talking to these NPCs still informs how I think about AI, other human beings and how it feels to create meaning within artificial environments.

### Critical Reflection 

### Results + Evaluation

### Ideas for Future Iterations

### Helpful Labs

Week 4 — The transfer learning principles we explored in these exercises (using pre-trained models + their foundation of learned features that can be adapted to new tasks) helped me refine my model using GPT-2's pre-trained tokenizer and vocabulary, this allowed my model to focus more on learning character personalities rather than struggling with basic language comprehension

Week 5 — Provided the foundational training pipeline and character-level tokenization approach that I adapted for structured dialogue generation, also taught me how transformer models learn sequential patterns through attention mechanisms

### References

- Lankoski, P. and Björk, S. (2007). Gameplay Design Patterns for Believable Non-Player Characters. _Digital Games Research Association Conference_, 4.
- Pickett, G., Khosmood, F. and Fowler, A. (2021). Automated Generation of Conversational Non Player Characters. _Proceedings of the AAAI Conference on Artificial Intelligence and Interactive Digital Entertainment_, 11(4), pp.92–98.
- Tanenbaum, J. and Bizzocchi, J. (2009). Close Reading Oblivion: Character Believability and Intelligent Personalization in Games. _Loading_..., 3(4).
- Mori, M., MacDorman, K. and Kageki, N. (2012) ‘The uncanny valley’, _IEEE Robotics & Automation Magazine_, 19(2), pp. 98–100.
- Swastik, R. (2025) ‘Breaking Language into Tokens: How Transformers Process Information?’, Hugging Face Blog, 3 May. Available at: https://huggingface.co/blog/royswastik/transformer-tokenization-vocabulary-creation
- Toderici, G., Vincent, D., Johnston, N., Hwang, S.J., Minnen, D., Shor, J. and Covell, M. (2017) ‘Full resolution image compression with recurrent neural networks’, _Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)_, pp. 5306–5314.
- 
