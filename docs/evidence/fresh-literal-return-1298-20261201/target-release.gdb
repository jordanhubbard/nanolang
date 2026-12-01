set pagination off
break gc_release if ptr == (void *)0xaaaaab513a18
commands
silent
printf "TARGET_GC_RELEASE\n"
bt 16
continue
end
run
bt
