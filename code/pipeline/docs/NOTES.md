## PLAN
Right now model is >5x bigger than feasible for FPGA
Performance is pretty decent on lower rounds. see most recent under train_plots/

Long term: rolling context window design. would like to test this on a simulation first, where i run inference on a trained model feeding it a rolling window of data to predict on and seeing how it handles continuity of shots in its context. this needs new data generation; you can't just generate 100 round experiments because theres only one label for that 100 round block, we need to see how STIM can give continuity in this sense for simulated inference environment. then feed it the whole experiment in rolling-window fashion.

### next things to try in training
Most useful next steps for experimentation: 
- [x] train and test on rounds 1-10. round 3 as floor is not super logical
- [] with this use the dynamic probability config for generating data
- [x] run trials on x memory experiment independently
- look into comparing MWPM and transformer architectures in simultaneous experiments e.g. x and z same time like in real life. 
- check out learned-feature-per-stabilizer performance. in order to do this we need the following:
    1. write custom training code. custom feature needs gradient backprop to before features even get embedded in the pipeline. `loss.backward()` automatically propagates only to embedding logic, but id have to extend it to also hit the learned feature that is encoded pre-embed. need to read into alphaqubit architecture to understand how they did this and which code i need to specifically hand write
    2. thats basically the crux of it