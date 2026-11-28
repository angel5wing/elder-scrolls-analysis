# You Have My Ear, Citizen: A Comparative Analysis of Sequence Models in _Oblivion's_ NPC Dialogue Generation

![funny NPC](assets/funny%20haha%20photo.png)

## Introduction 

My research investigates a peculiar phenomenon familiar to anyone who has engaged in conversation with the various NPCs inside _The Elder Scrolls IV: Oblivion_  —
the unsettling experience of interacting with artificially constructed minds that feel simultaneously 'intelligent' yet completely strange and unfamiliar. Whilst machine learning applications in game design typically strive to minimize this _uncanny valley_ effect, I am drawn to exploring how different AI architectures deliberately construct this eerie sense of artificial consciousness, particularly in the context of NPC dialogue generation systems. My central research question examines whether differences in machine learning architectures (specifically how Transformers vs. RNNs process and generate language) manifest as perceivably different forms of artificial personalities that players can intuitively sense through conversational interaction.

As an English grad, I've always been fascinated by the differences between natural and constructed languages. This interest has naturally extended itself into the immersive worlds of my favourite video games and the generative systems that bring them into existence. I remember spending hours exploring the villages of Cyrodiil, not even completing major questlines, choosing instead to follow random NPCs and observe them as they go about their daily routines. What struck me then (and continues to strike me today) is how often these aimless wanderings were rewarded with strange, subtle moments of narrative insight. You can follow random townspeople and catch them cheating on their spouses, you can follow groups of Skooma addicts on their monthly pilgrimmage to the city of Bravil so they can link up to do Skooma with other addicts, you can catch NPCs stealing from other people if their Responsibility level is low enough...you get the idea. There's no point, really, for all of these random events to be taking place in the background of the game's storyline, but they _do_, and as a child it always made me wonder what else these NPCs were up to that I didn't know about. And I think that's what made the game so immersive for me when I was younger and why I'm still so obsessed with it today.

There’s something undeniably uncanny about the way _Oblivion_’s Radiant AI system tried (and often failed) to simulate authentic human behaviour. But there's something even uncannier about being nostalgic for that sense of strangeness, especially when you remember that this game isn't that old. The NPCs didn’t _feel_ realistic, but they felt eerily artificial in a way that gave the world a distinct sense of magic, one that’s hard to find in the hyper-realistic titles of today. It feels strange to yearn for an experience so recent in my own memory — especially for something like _Oblivion_'s NPC interactions, which were often criticized for feeling hollow and wooden. But that clunky awkwardness is exactly what made them so memorable to me (and lots of others!) I think it reveals something important about the emotional resonance of early artificial intelligence development, and it also reflects how quickly AI has evolved alongside the gaming industry's relentless advancement towards complete, lifelike fidelity (which I oppose with a burning, fiery passion). 

With this project, I yearned to return to this unsettling, in-between space — where NPCs once felt _honestly_ artificial. To me, the obvious artificiality behind every NPC interaction in _Oblivion_ somehow makes them feel more authentic than the flawless AI characters of today. You get a real sense of the human developers at work behind every awkward conversation and their repetitive daily schedules. Through their Radiant AI system, these developers were just trying to create a world that felt more dynamic and alive, and to me, all of the technical glitches and strange conversations and pointless meanderings that came with its implementation are what made the game feel so real.

## Critical Reflection

At its core, this project is all about the development of AI and its early applications within the context of game design. This rich (and relatively young) critical space has always explored questions about agency, identity and consciousness, especially in its analysis of the games I love most. Of course, now I am compelled to discuss _Metal Gear Solid II: Sons of Liberty_ (Konami, 2001). This **incredible** game radically experimented with these concepts by completely subverting player expectations through layers of masterful, metafictional deception. The game initially presents itself as a straightforward sequel to the first title, where you continue playing as Solid Snake, only to reveal that you've actually been controlling an entirely different character the entire time, another soldier named Raiden. This deception operates on multiple levels: the mission you (as the player) have been trying to complete for the whole game turns out to be an elaborate simulation orchestrated by an advanced AI system, casting both **you _and_ Raiden** as unwitting participants in an undercover experiment designed to test information control and manipulation. 

It's a really complex plot, but basically Raiden was manipulated into believing he was on a mission to stop terrorists at an offshore facility, when in reality he was unknowingly re-enacting Snake's original mission from the first game in a simulation designed to test the AI's ability to **control human behaviour** and **create the perfect soldier**. This game doesn't just break the fourth wall, it deconstructs it completely, forcing players to question not only reality within the game-world but also fundamental assumptions about agency, identity, and consciousness in digital spaces — whether the choices they make as players are truly their own, or simply the predictable outcomes of carefully designed systems, whether their sense of self can be manipulated through constructed experiences, and whether there's any meaningful distinction between 'authentic' consciousness and convincing simulations of it when both produce the same subjective experience of being alive and making decisions. It's also a beautifully scathing criticism of the American military-industrial complex. I genuinely think about this game all of the time and I still cannot believe it predicted this once-dystopian political horror scenario back in the early days of 2001.

I'm a huge fan of Ian Bogost's brain and his critical work is really relevant to all of these different discussions — his concept of **alien phenomenology** provides a crucial framework for my project, particularly his discussions about how computational systems possess their own forms of agency that operate independently of human intention. Bogost essentially argues that all objects, including computational systems, have their own ways of being and acting in the world. He calls this an 'object-oriented ontology' (Bogost, 2012). I like this perspective because I find it helpful for
understanding why I am still so fascinated by these different games from my childhood and how they function as more than just entertainment. Their narratives become spaces where different forms of agency: human, artificial and hybrid can interact in novel ways. 

_Metal Gear Solid_'s brilliant metafictional structure doesn't just manipulate the player's narrative experience, it highlights (rather terrifyingly) how computational systems can possess what Bogost describes as their own _alien_ logic that shapes human behaviour in ways that aren't immediately perceptible. When you (as the player) realise that the mission you've been striving to achieve for hours on end is actually a simulation created by an advanced AI system, your entire understanding of your role in the narrative collapses. You're forced to confront the  unsettling reality that your sense of agency as a player, your false belief that you were actively co-creating the game's storyline through your own choices and actions, was itself an illusion carefully constructed by invisible algorithms operating according to their own logic. This revelation fundamentally destabilizes your understanding of what's real within the game world and exposes the deceptive nature of artificial consciousness — how computational systems can create convincing illusions of agency and self-awareness that _feel_ authentic until their underlying mechanisms are (hopefully) revealed.

## Approach + Process

### Initial Transformer Implementation + Hybrid Tokenization 

For the first phase of this project, I started off by adapting our existing nanoGPT framework from our homework exercises to work with character-specific dialogue data instead of Shakespeare text. I put together my own dataset by copying + pasting dialogue samples from the Oblivion wiki, focusing specifically on class-based character interactions for my research. Then I implemented a custom tokenization approach to help the model better understand the relationship between character identity and dialogue patterns, and trained this model on an expanded dataset I made by adding the rest of the dialogue from the wiki and improving its structure/formatting. Whilst these outputs were pretty nonsensical, this exploratory phase was very rewarding and I started to see some emerging evidence of _some_ successful character differentiation.

**Project Files:**
- [Model Adapted from Week 5](initialTrainer.py)
- [Small Dialogue Sample Dataset](initial_dialogue.txt)
- [Optimized Model w/ Hybrid Tokenization System](tokenizerTrainer.py)
- [Improved + Expanded Dialogue Dataset](expanded_dialogue.txt)

### Transfer Learning with GPT-2

I experienced the most technical difficulties during this phase whilst trying to train an existing GPT-2 model on my newly-expanded dialogue dataset. What ended up working for me was simplifying my complex formatting that I had implemented during the first phase of this project and removing all the complex structural tokens I'd established for my optimized Transformer model, e.g., `[CHARACTER: X]` `[DIALOGUE START]` became `"Character: dialogue"`, which is more compatible with GPT-2's pre-training structure. This fine-tuning process was _much_ faster than training from scratch, and the outputs produced by this model in particular provided me with a stable baseline that I could compare against my other architectural explorations.

**Project Files:**
- [Simplified Transfer Learning Model](transferTrainer.py)
- [Improved + Expanded Dialogue Dataset](expanded_dialogue.txt)
  
### GRU Implementation + Parameter Optimization

Lastly, I decided to compare these baseline Transformer outputs to the outputs created by a simple recurrent neural network. To achieve this, I began researching gated recurrent units (GRUs) and adapted my existing model to observe how sequential processing rendered the personalities of different artificial characters. My paramter-tuning experiments were particularly insightful and I saw how this process of statistical balancing _can_ directly influence artificial personality expression, even with very limited data!

**Project Files:**
- [GRU Model](gruTrainer.py)
- [Improved + Expanded Dialogue Dataset](expanded_dialogue.txt)

## Results + Evaluation

What a wild ride this project has taken me on! Although I unfortunately ended up wasting a lot of time trying to optimize the performance of my models to the best of my ability instead of the datasets I was using to train them, this development process has still provided me with a lot of valuable insight about how different computational architectures fundamentally shape artificial personality creation and expression. 

Despite the garbled outputs produced by my initial Transformer model, I was still fascinated to observe preliminary evidence of successful character differentiation emerging from the hard-won efforts of these powerful attention mechanisms. For example, even with my tiny and terribly-structured first dataset, the dialogued created by the first Citizen character is much shorter and simpler than the other characters and seems to make more (garbled) references to actual places and cities in Cyrodiil, whereas the Imperial Guard's dialogue features much longer and more structurally complex words. I think this is very interesting because there are fewer excerpts from the Imperial Guard characters in my dialogue dataset, yet this iteration of my model was still able to internalise and reflect these subtle linguistic complexities. 

To me, this signals something very crucial about how Transformers create their artificial personalities: their ability to attend to **all parts** of the input sequence **simultaneously** allows character identity markers to persistently influence the resulting dialogue generation. Essentially these attention mechanisms were able to maintain a more consistent awareness of 'who' was speaking, which manifested as these subtle (but perceptible) linguistic patterns for each character class!

Samir's suggestions about exploring pre-trained language models instead of training from scratch changed _everything_ for me. I realized I had been trying to 'reinvent the wheel' as it were, forcing my tiny models trained on my tiny datasets to learn basic English language patterns alongside very strange and lore-specific dialogue nuances simultaneously. Transfer learning simplified this entire process for me considerably, leveraging GPT-2's solid understanding of vocabulary and grammatical structures that had already been trained on millions of textual examples. So, instead of wasting time trying get my model to understand that 'greetings' and 'farewell' were real English words, I could focus this fine-tuning process specifically on teaching it the subtle differences between how Imperial Guards speak versus Mages or Citizens.

However, even this simplified approach humbled me deeply. I still wasn't really seeing an improvement with my outputs until Samir pointed out that GPT-2's 124+ million parameters were vastly oversized for my (modest) dataset comprised of 175 dialogue pairs and 4,300 tokens. This is why my carefully crafted structural tokens like `[CHARACTER: X]` and `[DIALOGUE START]` were actually messing up the training process rather than easing it. Essentially this massive model had enough capacity to simply memorize my formatting elements without actually learning the underlying relationships I was trying to teach it. 

These insights shifted my research focus from trying to achieve perfect, coherent outputs to understanding how different computational architectures approach the same challenge. I realized I could turn this setback into a comparative study, examining how sequential processing models like GRUs might handle character-specific dialogue generation differently than attention-based Transformers. 

I trained a very simple GRU model on the same dataset of dialogue excerpts, and again found myself disappointed by the initial outputs. Whilst achieving comparable loss reduction, the outputs became increasingly more fragmented, spitting out basic words and floating punctuation marks that felt mechanically repetitive and infinitely more 'robotic'. I realized that these results were actually the whole point of my comparative study — they perfectly demonstrate
how RNNs structurally constrain personality creation as a result of their sequential processing limitations. Essentially, as information was moving through the GRU's hidden states, those crucial structural tokens I'd established at the beginning of each sequence became increasingly compressed and diluted as they made their way through the network. This wasn't necessarily a failure of the model, it actually demonstrates (rather helpfully) how memory compression affects identity consistency in character-specific dialogue generation.

My attempt to optimise the GRU model via parameter-tuning produced the most interesting outputs for the purposes of my research. The 'conservative' parameters produced thoughtless personalities that essentially generated nothing, whilst adjusting the model's `temperature` and `top-k` values to be more 'creative' generated completely incoherent semantic combinations. Experimenting around with these different parameter settings gave me much more insight into how statistical control mechanisms can directly influence the model's approach to character-specific dialogue generation. I think this is my most
interesting finding — I learned that different language models don't just process information differently, their structural differences lead to completely different approaches to dialogue generation. My Transformer models were able to generate slightly more consistent linguistic patterns for each character via sustained attention to identity context, whilst my GRU models failed to create any sort of consistent character speech because of the way information travels and becomes compressed through their hidden states. 

## Ideas for Future Iterations

First and foremost, I need to address my dataset goofs. I realize now that I spent way too much time trying to optimize my existing model architectures when the real limitation was the size (and probably structure) of my dataset itself. I wasted a lot of time experimenting with different tokenization approaches and training configurations, foolishly thinking this would finally make my outputs more coherent. I think my models were probably performing as well as they could have given the constraints of training on only 175 dialogue pairs. In the future I will definitely prioritize and spend more time in the dataset exploration/creation phase, ideally collecting several thousand character-specific dialogue examples from multiple _Elder Scrolls_ games, or even branching out to include dialogue from similar fantasy RPGs to create more robust training data.

This part hurts me the most...I really wish I had applied the same parameter-tuning experiments to my Transformer model so I could compare those outputs more holistically to my GRU model. The conservative/balanced/creative generation settings (created by messing with `temperature` and `top-k` values) taught me more about how artificial personalities emerge from statistical decision-making than any of my architectural optimizations did. I think testing these same parameter configurations on my Transformer model would have provided a much more complete analysis of how different architectures respond to the same generation constraints. I'd also want to develop better evaluation metrics for character consistency beyond my current (and arguably very subjective) assessments of whether outputs 'feel' different from each character class. Not saying my womanly intuition is ever wrong, though.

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

The brilliant mind of Samir Rajesh! c:

## AI Disclosure

[Here is a chatlog](https://claude.ai/share/5b1d9909-5046-4eb8-b7d4-4b434a287e9e) that I used to debug my code during the transfer learning phase of this project. Essentially I kept running into SSL certificate errors that I didn't understand as well as variable/scoping issues when trying to download GPT-2 weights from HuggingFace.
