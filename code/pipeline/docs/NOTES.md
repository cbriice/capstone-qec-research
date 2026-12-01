## PLAN
Right now model is >5x bigger than feasible for FPGA
Performance is pretty decent on lower rounds. see most recent under train_plots/

Long term: rolling context window design. would like to test this on a simulation first, where i run inference on a trained model feeding it a rolling window of data to predict on and seeing how it handles continuity of shots in its context. this needs new data generation; you can't just generate 100 round experiments because theres only one label for that 100 round block, we need to see how STIM can give continuity in this sense for simulated inference environment. then feed it the whole experiment in rolling-window fashion.

### next things to try in training
Most useful next steps for experimentation: 
- [x] train and test on rounds 1-10. round 3 as floor is not super logical
- [x] with this use the dynamic probability config for generating data
- [x] run trials on x memory experiment independently
- look into comparing MWPM and transformer architectures in simultaneous experiments e.g. x and z same time like in real life. 
- check out learned-feature-per-stabilizer performance. in order to do this we need the following:
    1. write custom training code. custom feature needs gradient backprop to before features even get embedded in the pipeline. `loss.backward()` automatically propagates only to embedding logic, but id have to extend it to also hit the learned feature that is encoded pre-embed. need to read into alphaqubit architecture to understand how they did this and which code i need to specifically hand write
    2. thats basically the crux of it
    3. UNLESS some `nn.Parameter` shit that daniel mentioned?

**idea**
when LR was accidentally 1e-4 instead of 5e-4 the model learned slowly but increasing from 1e-4 to 5e-4 tightens the range up considerably. however at larger round blocks e.g. 7-10 the model stays pretty diverged from mwpm optimum whereas it is very tightly coupled with mwpm optimum in earlier rounds 1-4. **hypothesis**: the model is not done learning the longer rounds. given there is a direct increase in performance seemingly proportional to the increase in LR from 1e-4 to 5e-4 i believe a training curriculum which introduces greater round lengths with a higher LR e.g. 1e-3 after 2-3 epochs of lower rounds it will help the model traverse the long-round optimization space quicker. my intuition tells me the model has not finished learning in these cases. 

use memory z dynamic p as baseline
- easy test: run normal training with 1e-3 constant and see what happens
    - result: huuuuuuge gain in performance we are so fuckin back.
- one more test bc why not: 5e-3 bumping it up again. see if we can get underneath MWPM or if it bounces around and out of the minimum
    - from watching live logs, seeing that loss performance is slightly worse at same checkpoints up until about ~20-25k steps, then it continued to improve whereas previous run at 1e-3 plateaued and never saved best model after 3 epochs. current run still having a better model midway thru epoch 4
    - incredibly effective
- 1e-2 is way too high

conclusion from easy tests: 
1. loss landscape is pretty similar for higher rounds compared to lower rounds but this doesnt mean generalization comes for free. it seems like you have to traverse a greater distance in the loss space but somehow the topology mirrors that of loss space underneath. i am inferring this from the peak patterns resembling each other
2. 5e-3 approaches the ceiling of feasible loss before you start bouncing out of all your mins
3. the shape of loss scape is determined by the DEM that produces the data and the fact that transformer basically finds the same exact rut as MWPM is very interesting. like the transformer really has no reason to match MWPM's performance directly but the best transformer run ive achieved is almost identical to MWPM until r=7 when it diverges. 
    - notes on this: we use features that encode the topology of the surface code. MWPM is an algorithm derived from 

plan: 
1. 3 epochs 1e-3 rounds 1-5. no single best model was saved in most recent round after epoch 3, so the loss space has at least a local min after 3 epochs at this LR
2. 2 epochs rounds 5-10 (could be 3?), LR 5e-3 (1e-2? maybe aggressive)