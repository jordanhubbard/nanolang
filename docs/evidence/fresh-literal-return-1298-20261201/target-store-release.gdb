set pagination off
break gc_release if ptr == (void *)0xaaaaab513a18
commands
silent
printf "TARGET_GC_RELEASE\n"
bt 16
continue
end
break original-eval.c:6762
commands
silent
printf "OBSERVED_FIELD_STORE\n"
p owner->value.as.struct_val
p i
p value
continue
end
run
bt
