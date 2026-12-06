# My two reviewed status clarifications

I apply the two advisory changes explicitly requested by my approved schema
review. I preserve the reviewed contract bytes.

An accepted record requires total_bytes == retained_bytes for each pipe.
An overflow record is refused data with total_bytes > retained_bytes.

I require sample_start_ns < first_read_zero_ns <= eof_processing_complete_ns
<= sampler_reap_observation_ns for each pipe. I qualify a pre-start EOF stamp
as refused data. I add no schema field and change no parent window or deadline.
