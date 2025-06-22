## Research Log
### Phase 1.1 — Adapting Existing Infrastructure

My development process began by adapting the nanoGPT exercises from Week Five and reformatting the code to work with character-specific dialogue data instead of raw Shakespeare text. I found [lots of resources online](https://en.uesp.net/wiki/Oblivion:Generic_Dialogue) for creating my own 'dataset' using real exercepts from Oblivion's Radiant AI dialogue system. At this point, I didn't know what I was getting myself into, and I just wanted to try reformatting these small dialogue samples as training sequences to feed into the same nanoGPT model from our homework exercises. I kept things
very simple and only included two bits of data pertaining to the **class** of the **character speaking** as well as their accompanying **dialogue**.

<p align="center">
  <img src=https://git.arts.ac.uk/22045633/ml-submission/assets/956/013cff4d-83d2-44f2-ae93-80448306e2fd width="600">
</p>

The results, whilst being a garbled mess, were still very interesting! The model did essentially 'learn' _something_ over the course of its training epochs, at least to some degree — the training loss value started at 4.3 and steadily decreased to around 0.84. 


![output_1](https://git.arts.ac.uk/22045633/ml-submission/assets/956/84f18f5e-205e-4c96-88e2-499d2a691410)



I think the most promising takeaway from this initial experiment reveals itself in the linguistic patterns of the Imperial Guard character — although completely incoherent, its underlying structure does _feel_ different and more methodical to other character profiles, e.g., the babbling produced by the more inquisitive Mage dialogue. I can't explain it but it does! I also found it interesting how my model seemed to interpret these preliminary distinctions in speech patterns based on very little training data.

However, these results confirmed a few suspicions I had in the back of my mind about this current approach, even with its
limited amount of data. These outputs clearly show a lack of understanding that `"Class:"` and `"Dialogue:"` represent different types of information that should be processed accordingly. Instead, my current model is treating these entire training sequences as a continuous stream of text to predict. I think when it comes across certain characters who have a bit more training data on them (such as the Imperial Guards), it learns _some_ statistical patterns about their speech, but it doesn't develop a deeper understanding that class designations should fundamentally influence how the dialogue portion gets generated.

---

### Phase 1.2 — Data Structure Experimentation

I started thinking a bit deeper about my current data structure and began to research how Transformer architectures and
other natural language processing models organize different types of data and their relationships. Essentially I learned that this is a common problem and implementing clear and consistent formatting rules (especially to datasets you're curating yourself) can dramatically improve your outputs, so I restructured my data to look like this!


<p align="center">
  <img src=https://git.arts.ac.uk/22045633/ml-submission/assets/956/8bcfc935-4edc-4dff-8beb-bb4d541aead5 width="500">
</p>


This structure maintains much clearer boundaries between these different types of information and provides some context
for each conversation, which will become more important later when I expand the dataset and add all sorts of dialogue from all over the game. It works by using special brackets and explicit markers to create **token boundaries** — these help the model understand when it's processing identity information versus when it's generating dialogue. 

<p align="center">
  <img src=https://git.arts.ac.uk/22045633/ml-submission/assets/956/74e9f762-5c78-4970-91a9-316ea2cc143a width="400">
</p>

My next step involved slightly editing my existing training pipeline (adapted from our Week 5 exercises) as I needed to ensure my model would learn to treat these special tokens like `[CHARACTER:]` and `[DIALOGUE START]` as meaningful boundaries rather than just random character sequences. I created a hybrid tokenization system using a `StucturedTokenizer()` class that designates specific words (e.g., `[CHARACTER:]`, `[DIALOGUE START]`, `[DIALOGUE END]` as structural markers that should be treated/processed as atomic units. I figured this would be an overall improvement to my training pipeline because it would treat `[CHARACTER:]` as a single semantic unit that (should) activate specific behavioural patterns, rather than learning statistical relationships between individual characters.

<p align="center">
  <img src=https://git.arts.ac.uk/22045633/ml-submission/assets/956/301f2d74-2c9d-4d18-9a86-9cfda7646506) width="700">
</p>


Well, my research definitely wasn't for nothing because these changes really did improve the quality of my outputs!
Most importantly, it seems like my model has effectively internalized the semantic boundaries established by my `StructuredTokenizer()` class. This is supported by the training loss values dropping from 4.75 to 0.73, which indicates strong pattern learning! I didn't want to let myself get too excited because the outputs were still incoherent gibberish, but I figured this was because my dataset was really small (I was only experimenting around with this approach at this stage), and my code had only extracted 41 individual characters for dialogue content during training, which is pretty constrained!

<p align="center">
  <img src=https://git.arts.ac.uk/22045633/ml-submission/assets/956/cede9240-8942-4920-b69e-f0e123941062 width="300">
</p>

---

### Phase 1.3 — Expanded Datasets

My nexts steps seemed pretty intuitive — include the rest of the dialogue excerpts from the Oblivion wiki instead of just the general-purpose responses in order to expand the scope of my dataset. This took a bit of time to restructure by hand but the results were well worth it! My new dataset expanded the range of my outputs from 11,587 to 31,368 characters, which is nearly a 3x increase, and the amount of training tokens went from 6,172 to 15,958. Luckily these new outputs still beautifully demonstrated that same structural understanding from my tokenization approach during the last run.

![output_3](https://git.arts.ac.uk/22045633/ml-submission/assets/956/e883ec9e-e387-42ce-8a7c-7e0d4080dc12)

Again, these outputs are nowhere close to perfect English, but they're recognizably language-like and seem to possess proper word boundaries, sentence structures and even some grammatically correct phrases (kinda)! Essentially this expanded dataset is helping my model generate text that feels distinctly different from random character sequences.

This is the part where I started to get excited because you can already see some distinct linguistic patterns emerging... the Imperial Guard character seems to use longer, more complex sentence structures (`Brisidour, and ingon day of uas inc ycesingit illethand...`) whereas the Merchant character's sentences are much shorter and simpler (`bomnth ere othe pomore not omase...`). The vocabulary of the Mage's dialogue is also markedly different than the other characters and seems to reflect a different kind of complexity (perhaps because of proximity to scholarly/otherwordly knowledge?), e.g. `henkopomeghe ouyssochreyones...`

---

### Phase 2 — Transfer Learning Experimentation

Samir was looking over my shoulder whilst I was filling out my documentation and helpfully suggested exploring pre-trained language processing models (he specifically mentioned looking into autoregressive models) that already understand English vocabulary + grammatical structures, and fine-tuning an existing model like GPT-2 using my Oblivion dialogue excerpts instead of training from scratch. He also helped me adapt the existing code structure for the image classification/transfer learning tasks in Week 4 to instead work with text and language as well as with my custom Oblivion dialogue dataset after I kept receiving SSL certificate errors when attempting to download pre-trained weights. He mentioned that GPT-2's parameter size (124M+) was way too big for my dataset (175 dialogue pairs, ~4,300 tokens) and that's why my complex hybrid tokenization system was interfering with the model's ability to learn meaningful dialogue patterns. We tried simplifying from my custom structural tokens `[CHARACTER: X][DIALOGUE START]` to plain text format, e.g. `"Character: dialogue"` so the model would learn to generate natural dialogue content rather than memorizing and repeating my structural formatting tokens.

<p align="center">
  <img src=https://git.arts.ac.uk/22045633/ml-submission/assets/956/e721a72a-6564-46ee-8556-26dbd57995c0 width="600">
</p>

Whilst these outputs might seem...underwhelming at first, they're actually pretty insightful for the purposes of my research! This simplified approach led to a much more stable training process, with clear loss reduction (10.9 → 6.1), thus providing a working baseline for my architectural comparisons as well as evidence that my simplified Transformer model is internalizing _something_ from my dialogue dataset. I know the outputs are still terribly fragmented but I think this information is insightful and reveals how attention mechanisms struggle to generate character-specific dialogue with limited data, and I became excited for the next phase of my research to see how other architecures would attempt the same task.

---

### Phase 3 — RNN Research + Implementation

I did the graduate diploma last year and really only looked at CNNs for my submission during that term, so I was a bit nervous undertaking this next phase of my project. I decided to compare my semi-functional Transformer baseline to the outputs generated by an RNN, which process language a little differently than Transformer architectures. Transformers (like GPT models) work by taking in all of your input data at the same time and using these smart little 'attention' mechanisms to 'focus' on whatever the model deems as important over the course of its training epochs. RNNs, on the other hand, process your input data one step at a time, maintaining a contextual memory that helps them generate outputs based on what they’ve seen so far. Samir helped me work out which specific RNN architecture to implement for the purposes of my comparative analysis and recommended something called a GRU (not the minion guy) as essentially they have the most simplified structure of an RNN (less parameters). 

Samir helped me tweak the code a bit to implement the sequential processing technique used by RNNs → `self.gru = nn.GRU(input_size=config.n_embd, hidden_size=config.n_embd, num_layers=config.n_layer)`

<p align="center">
  <img src=https://git.arts.ac.uk/22045633/ml-submission/assets/956/af97c2aa-c651-4704-bcb4-b64dbd565d59 width="600">
</p>

I wasn't really sure _what_ to make of these results at first...my GRU model shows some sort of reduction in loss during training (10.87 → 6.44) but these outputs for each character profile seem even more incoherent than the ones generated by my Transformer model. They're just fragments of punctuation and random special characters, not even gibberish, really — it seems like this GRU model can only generate words like `The`, `but`, `is` and `and`. I really didn't know why this was happening (I guess I was sort of expecting the GRU outputs to be better?) but Samir told me these outputs actually kinda made sense because of the way RNNs process tokens sequentially and that this was probably because of my data formatting structure. From my (limited) understanding, the outputs from my Transformer architecture were slightly better because these attention mechanisms can constantly go back and refer to the part that denotes whatever character is speaking at the beginning of the dialogue excerpt whereas RNNs lose a lot of this precious structural information as a result of being compressed through multiple 'hidden states' during the training process. That's why the outputs from the RNN are just random whole words and punctuation marks, it seems like it has learned certain punctuation patterns + words that pop up frequently in the training data, but it hasn't internalized the connection between those patterns and specific character types.

### Phase 3.1 — GRU Optimization

My next phase involved researching some potential architectural improvements in order to address these nonsensical outputs. I stumbled upon this wonderful website called PapersWithCode which ended up becoming a valuable machine learning research tool for this part of the process, specifically this paper filed under [Residual Gru](https://arxiv.org/abs/1608.05148v2) which incorporates the concept of residual connections within ResNets in order to improve training stability for GRU architectures. Essentially residual connections are weaved between neural networks layers in order to preserve certain bits of information from the input data as they make their way through the network during training. This paper was focused more on image compression tasks, but I wanted to see if this approach could be used with language processing as I was hoping and praying the functionality would be the same and this approach would help my GRU model maintain character consistency across longer sequences.

![gru_2](https://git.arts.ac.uk/22045633/ml-submission/assets/956/d49f6bfd-2fa2-4725-9b44-d17255a9ed10)

Samir also suggested experimenting around with the model's parameters themselves and the way they generate text to see if this would affect the outputs as well, specifically the parameters related to `temperature` and `top-k`. `Temperature` controls how 'exploratory' the model is and how willing it is to take certain 'risks' during the generation process, whereas `Top-k` accounts for how many vocabulary options the model is able to consider → the higher the value, the more possibilites the model has to choose from. This is why you see these different 'personality' generations for the outputs in this phase. A **conservative** generation (`temp=0.5`, `top_k=10`) creates safe, predictable personalities that stick to the most statistically likely patterns, a **balanced** generation (`temp=0.8`, `top_k=20`) tries to create more varied personalities that are able to balance predictiablity/creativity whilst the outputs created by a **creative** generation (`temp=1.0`, `top_k=40`) process are much more experimental and unpredictable, as high `temperature` and `top-k` values allow the model to choose less probable words from a much larger vocabulary base. 

Researching this specific part of the project was very interesting to me and let me explore certain ideas and concepts that were more closely aligned with what I was actually trying to understand through this development process. This process of parameter tuning and statistical balance is essentially what game developers are trying to achieve for the purposes of their own AI characters — there seems to be this statistical 'sweet spot' between consistency and creativity in order to create convincing artificial personalities that don't come off as mechanical or 'robotic'. 

You can see these ideas reflected by these outputs a little bit. I'm not really sure if my research into residual connections paid off or not (I also definitely could have implemented them incorrectly or maybe they don't work as effectively with language processing tasks?), as you can see the loss progession starts at 10.83 and drops to 6.80 towards the end of training, which isn't really that different compared to the first iteration of this GRU model. But the outputs created by these different generation techniques were interesting to evaluate! The conservative generations were absolutely god-awful and mainly produced punctual fragments and structural tokens, which I think is because the model was so focused on 'safe' or more predictable choices that it got stuck on the most common elements of my dialogue data. The balanced generation finally brought some actual words into the mix and shows more complex token combinations, e.g., `Main conversation Citizen` and character-type mixing, indicating the model is able to arrange the linguistic patterns it _has_ learned in more complex ways. The outputs produced by the creative generation process are crazy and completely nonsensical but it's so cool to see how these little tweaks in my model's parameters actually affect the outputs significantly! It's also a strange and weird (perhaps...even uncanny) feeling to be working with a type of technology that is actively learning alongside you, and being part of that process. It's like, weirdly maternal... Um...anyways. The results from my creative generation technique definitely have the most complex combinations (e.g., `Imperial Murderitive Fighter`...how the hell did it even come up with that) which signal to me that the model is freely mixing character-related concepts but losing overall coherence completely.
