# Architectures of the Uncanny: A Comparative Analysis of Sequence Models in NPC Dialogue Generation

![funny NPC](https://git.arts.ac.uk/22045633/ml-submission/assets/956/920efc64-acef-4dbc-9876-f8cc1b78c40e)

### Introduction 

My research investigates a peculiar phenomenon familiar to anyone who has engaged in conversation with the various NPCs inside _The Elder Scrolls IV: Oblivion_  —
the unsettling experience of interacting with artificially constructed minds that feel simultaneously 'intelligent' yet completely strange and unfamiliar. Whilst machine learning applications in game design typically strive to minimize this _uncanny valley_ effect, I am drawn to exploring how different AI architectures deliberately construct this eerie sense of artificial consciousness, particularly in the context of NPC dialogue generation systems. My central research question examines whether differences in machine learning architectures (specifically how Transformers vs. RNNs process and generate language) manifest as perceivably different forms of artificial personalities that players can intuitively sense through conversational interaction.

As an English grad, I've always been fascinated by the differences between natural and constructed languages. This interest has naturally extended itself into the immersive worlds of my favourite video games and the generative systems that bring them into existence. I remember spending hours exploring the villages of Cyrodiil, not even completing major questlines, choosing instead to follow random NPCs and observe them as they go about their daily routines. What struck me then (and continues to strike me today) is how often these aimless wanderings were rewarded with strange, subtle moments of narrative insight. You can follow random townspeople and catch them cheating on their spouses, you can follow groups of Skooma addicts on their monthly pilgrimmage to the city of Bravil so they can link up to do Skooma with other addicts, you can catch NPCs stealing from other people if their Responsibility level is low enough...you get the idea. There's no point, really, for all of these random events to be taking place in the background of the game's storyline, but they _do_, and as a child it always made me wonder what else these NPCs were up to that I didn't know about. And I think that's what made the game so immersive for me when I was younger and why I'm still so obsessed with it today.

There’s something undeniably uncanny about the way _Oblivion_’s Radiant AI system tried (and often failed) to simulate authentic human behaviour. But there's something even uncannier about being nostalgic for that sense of strangeness, especially when you remember that this game isn't that old. The NPCs didn’t _feel_ realistic, but they felt eerily artificial in a way that gave the world a distinct sense of magic, one that’s hard to find in the hyper-realistic titles of today. It feels strange to yearn for an experience so recent in my own memory — especially for something like _Oblivion_'s NPC interactions, which were often criticized for feeling hollow and wooden. But that clunky awkwardness is exactly what made them so memorable to me (and lots of others!) I think it reveals something important about the emotional resonance of early artificial intelligence development, and it also reflects how quickly AI has evolved alongside the gaming industry's relentless advancement towards complete, lifelike fidelity (which I oppose with a burning, fiery passion). 

With this project, I yearned to return to this unsettling, in-between space — where NPCs once felt _honestly_ artificial. To me, the obvious artificiality behind every NPC interaction in _Oblivion_ somehow makes them feel more authentic than the flawless AI characters of today. You get a real sense of the human developers at work behind every awkward conversation and their repetitive daily schedules. Through their Radiant AI system, these developers were just trying to create a world that felt more dynamic and alive, and to me, all of the technical glitches and strange conversations and pointless meanderings that came with its implementation are what made the game feel so real.

### Critical Reflection 

### Results + Evaluation

What a wild ride this project has taken me on! Although I unfortunately ended up wasting a lot of time trying to optimize the performance of my models to the best of my ability instead of the datasets I was using to train them, this development process has still provided me with a lot of valuable insight about how different computational architectures fundamentally shape artificial personality creation and expression. 

Despite the garbled outputs produced by my initial Transformer model, I was still fascinated to observe preliminary evidence of successful character differentiation emerging from the hard-won efforts of these powerful attention mechanisms. For example, even with my tiny and terribly-structured first dataset, the dialogued created by the first Citizen character is much shorter and simpler than the other characters and seems to make more (garbled) references to actual places and cities in Cyrodiil, whereas the Imperial Guard's dialogue features much longer and more structurally complex words. I think this is very interesting because there are fewer excerpts from the Imperial Guard characters in my dialogue dataset, yet this iteration of my model was still able to internalise and reflect these subtle linguistic complexities. 

To me, this signals something very crucial about how Transformers create their artificial personalities: their ability to attend to **all parts** of the input sequence **simultaneously** allows character identity markers to persistently influence the resulting dialogue generation. Essentially these attention mechanisms were able to maintain a more consistent awareness of 'who' was speaking, which manifested as these subtle (but perceptible) linguistic patterns for each character class!

Samir's suggestions about exploring pre-trained language models instead of training from scratch changed _everything_ for me. I realized I had been trying to 'reinvent the wheel' as it were, forcing my tiny models trained on my tiny datasets to learn basic English language patterns alongside very strange and lore-specific dialogue nuances simultaneously. Transfer learning simplified this entire process for me considerably, leveraging GPT-2's solid understanding of vocabulary and grammatical structures that had already been trained on millions of textual examples. So, instead of wasting time trying get my model to understand that 'greetings' and 'farewell' were real English words, I could focus this fine-tuning process specifically on teaching it the subtle differences between how Imperial Guards speak versus Mages or Citizens.

However, even this simplified approach humbled me deeply. I still wasn't really seeing an improvement with my outputs until Samir pointed out that GPT-2's 124+ million parameters were vastly oversized for my (modest) dataset comprised of 175 dialogue pairs and 4,300 tokens. This is why my carefully crafted structural tokens like `[CHARACTER: X]` and `[DIALOGUE START]` were actually messing up the training process rather than easing it. Essentially this massive model had enough capacity to simply memorize my formatting elements without actually learning the underlying relationships I was trying to teach it. 

These insights shifted my research focus from trying to achieve perfect, coherent outputs to understanding how different computational architectures approach the same challenge. I realized I could turn this setback into a comparative study, examining how sequential processing models like GRUs might handle character-specific dialogue generation differently than attention-based Transformers. 

I trained a very simple GRU model on the same dataset of dialogue excerpts, and again found myself disappointed by the initial outputs. Whilst achieving comparable loss reduction, the outputs became increasingly more fragmented, spitting out basic words and floating punctuation marks that felt mechanically repetitive and infinitely more 'robotic'. I realized that these results were actually the whole point of my comparative study — they perfectly demonstrate
how RNNs structurally constrain personality creation as a result of their sequential processing limitations. Essentially, as information was moving through the GRU's hidden states, those crucial structural tokens I'd established at the beginning of each sequence became increasingly compressed and diluted as they made their way through the network. This wasn't necessarily a failure of the model, it actually demonstrates (rather helpfully) how memory compression affects identity consistency in character-specific dialogue generation.

My attempt to optimise the GRU model via parameter-tuning produced the most insightful outputs for the purposes of my research. The 'conservative' parameters produced thoughtless personalities that essentially generated nothing, whilst adjusting the model's `temperature` and `top-k` values to be more 'creative' generated completely incoherent semantic combinations. The process of tweaking and configuring these parameter setting taught me how artificial personalities aren't created sheerly through learned patterns + training data, they emerge by statistically balancing chaos and control directly within the model's decision-making architecture. Each parameter configuration was essentially creating a different psychological profile, with statistical control mechanisms acting as personality modulators. I think this is the most valuable result of my research — I learned that different architectures don't just process information differently, they can actually create fundamentally different expressions of consciousness. My Transformer models generated more consistent personality profiles via sustained attention to identity context, whilst my GRU models failed to create these consistent senses of personality because of the way information travels and becomes compressed by their hidden states.

### Ideas for Future Iterations

### Helpful Labs

**Week 4** — The transfer learning principles we explored in these exercises (using pre-trained models + learned features that can be adapted to new tasks) helped me refine my model using GPT-2's pre-trained tokenizer, this allowed my model to focus more on learning character personalities rather than struggling with basic language comprehension

**Week 5** — Provided the foundational training pipeline and character-level tokenization approach that I adapted for structured dialogue generation, also taught me how transformer models learn sequential patterns through attention mechanisms

### References

Lankoski, P. and Björk, S. (2007). Gameplay Design Patterns for Believable Non-Player Characters. _Digital Games Research Association Conference_, 4.

Pickett, G., Khosmood, F. and Fowler, A. (2021). Automated Generation of Conversational Non Player Characters. _Proceedings of the AAAI Conference on Artificial Intelligence and Interactive Digital Entertainment_, 11(4), pp.92–98.

Tanenbaum, J. and Bizzocchi, J. (2009). Close Reading Oblivion: Character Believability and Intelligent Personalization in Games. _Loading_..., 3(4).

Mori, M., MacDorman, K. and Kageki, N. (2012) ‘The uncanny valley’, _IEEE Robotics & Automation Magazine_, 19(2), pp. 98–100.

Swastik, R. (2025) ‘Breaking Language into Tokens: How Transformers Process Information?’, Hugging Face Blog, 3 May. Available at: https://huggingface.co/blog/royswastik/transformer-tokenization-vocabulary-creation

Olah, C. (2015). Understanding LSTM Networks. [online] Colah’s Blog. Available at: https://colah.github.io/posts/2015-08-Understanding-LSTMs/.

Dobilas, S. (2022). GRU Recurrent Neural Networks - A Smart Way to Predict Sequences in Python | Towards Data Science. [online] Towards Data Science. Available at: https://towardsdatascience.com/gru-recurrent-neural-networks-a-smart-way-to-predict-sequences-in-python-80864e4fe9f6/.

Toderici, G., Vincent, D., Johnston, N., Hwang, S.J., Minnen, D., Shor, J. and Covell, M. (2017) ‘Full resolution image compression with recurrent neural networks’, _Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)_, pp. 5306–5314.

The wonderful brain of Samir Rajesh
