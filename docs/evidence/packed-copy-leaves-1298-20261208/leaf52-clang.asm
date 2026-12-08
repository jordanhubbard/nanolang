
/vol1/nanolang/qualification-sidecars/packed-leaves-1298-1796712124246186644/controls/source-clang/obj/env.o:	file format elf64-littleaarch64

Disassembly of section .text:

000000000000e7cc <copy_struct_packed_span_52>:
    e7cc: ad408022     	ldp	q2, q0, [x1, #0x10]
    e7d0: b9403028     	ldr	w8, [x1, #0x30]
    e7d4: 3dc00021     	ldr	q1, [x1]
    e7d8: b9003008     	str	w8, [x0, #0x30]
    e7dc: ad008002     	stp	q2, q0, [x0, #0x10]
    e7e0: 3d800001     	str	q1, [x0]
    e7e4: d65f03c0     	ret
