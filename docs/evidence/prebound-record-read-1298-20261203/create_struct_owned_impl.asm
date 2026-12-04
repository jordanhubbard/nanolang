/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/approved-claude-reviews-20261203/symbol-lookup-body-analysis/nanoc_c.data:
(__TEXT,__text) section
_create_struct_owned_impl:
100029528:	sub	sp, sp, #0xb0
10002952c:	stp	x28, x27, [sp, #0x50]
100029530:	stp	x26, x25, [sp, #0x60]
100029534:	stp	x24, x23, [sp, #0x70]
100029538:	stp	x22, x21, [sp, #0x80]
10002953c:	stp	x20, x19, [sp, #0x90]
100029540:	stp	x29, x30, [sp, #0xa0]
100029544:	add	x29, sp, #0xa0
100029548:	mov	x23, x5
10002954c:	mov	x22, x4
100029550:	mov	x27, x3
100029554:	mov	x28, x2
100029558:	str	x1, [sp, #0x28]
10002955c:	mov	x19, x0
100029560:	mov	w8, #0x6
100029564:	str	w8, [x0]
100029568:	strh	wzr, [x0, #0x4]
10002956c:	strb	wzr, [x0, #0x6]
100029570:	str	w6, [sp, #0x24]
100029574:	cbz	w6, 0x100029660
100029578:	mov	x26, x7
10002957c:	strb	wzr, [sp, #0x30]
100029580:	add	x4, sp, #0x30
100029584:	mov	x0, x28
100029588:	mov	x1, x27
10002958c:	mov	x2, x23
100029590:	mov	x3, x7
100029594:	bl	_struct_carrier_layout_source
100029598:	cmp	w23, #0x0
10002959c:	mov	w8, #0x20
1000295a0:	csel	x20, x8, x1, eq
1000295a4:	cmn	x20, x0
1000295a8:	b.hs	0x100029a90
1000295ac:	mov	w8, #0x3fe1
1000295b0:	add	x25, x20, x0
1000295b4:	cmp	x25, x8
1000295b8:	b.hs	0x100029660
1000295bc:	ldr	x8, [sp, #0x28]
1000295c0:	ldr	x24, [x8, #0x20]
1000295c4:	cbnz	x24, 0x1000295ec
1000295c8:	mov	x21, x0
1000295cc:	mov	w0, #0x1
1000295d0:	mov	w1, #0x58
1000295d4:	bl	0x1002b9dac ; symbol stub for: _calloc
1000295d8:	mov	x24, x0
1000295dc:	mov	x0, x21
1000295e0:	ldr	x8, [sp, #0x28]
1000295e4:	str	x24, [x8, #0x20]
1000295e8:	cbz	x24, 0x100029a94
1000295ec:	str	x0, [sp, #0x8]
1000295f0:	sub	x8, x25, #0x1
1000295f4:	lsr	x8, x8, #5
1000295f8:	cmp	x8, #0x1ff
1000295fc:	b.hs	0x100029a94
100029600:	str	x20, [sp, #0x10]
100029604:	ldr	x21, [x24]
100029608:	cbnz	x21, 0x100029624
10002960c:	mov	w0, #0x1
100029610:	mov	w1, #0x808
100029614:	bl	0x1002b9dac ; symbol stub for: _calloc
100029618:	mov	x21, x0
10002961c:	str	x0, [x24]
100029620:	cbz	x0, 0x100029a94
100029624:	add	x8, x25, #0x5f
100029628:	lsr	x9, x8, #6
10002962c:	and	x24, x8, #0x7fc0
100029630:	sub	x11, x9, #0x1
100029634:	add	x20, x21, #0x8
100029638:	ldr	x0, [x20, x11, lsl #3]
10002963c:	str	x19, [sp, #0x18]
100029640:	cbz	x0, 0x1000296e4
100029644:	mov	x8, x0
100029648:	ldr	x10, [x8, #0x18]!
10002964c:	cbz	x10, 0x100029740
100029650:	ldr	x9, [x10, #0x8]
100029654:	str	x9, [x8]
100029658:	mov	x24, x10
10002965c:	b	0x100029760
100029660:	mov	x0, x28
100029664:	mov	x1, x27
100029668:	mov	x2, x23
10002966c:	mov	x3, #0x0
100029670:	mov	x4, #0x0
100029674:	bl	_struct_carrier_layout_source
100029678:	mov	x21, x0
10002967c:	mov	x24, x1
100029680:	mov	w0, #0x20
100029684:	bl	0x1002ba130 ; symbol stub for: _malloc
100029688:	mov	x25, x0
10002968c:	mov	x0, x21
100029690:	bl	0x1002ba130 ; symbol stub for: _malloc
100029694:	mov	x21, x0
100029698:	mov	x0, x24
10002969c:	bl	0x1002ba130 ; symbol stub for: _malloc
1000296a0:	cbz	x25, 0x100029a90
1000296a4:	cbz	x21, 0x100029a90
1000296a8:	mov	x2, x0
1000296ac:	cbz	x0, 0x100029a90
1000296b0:	mov	x0, x25
1000296b4:	mov	x1, x21
1000296b8:	mov	x3, x28
1000296bc:	mov	x4, x27
1000296c0:	mov	x5, x23
1000296c4:	bl	_struct_carrier_initialize
1000296c8:	mov	x24, #0x0
1000296cc:	str	x25, [x19, #0x10]
1000296d0:	cmp	w23, #0x1
1000296d4:	b.lt	0x1000299bc
1000296d8:	stp	x24, x19, [sp, #0x10]
1000296dc:	mov	w27, #0x0
1000296e0:	b	0x10002988c
1000296e4:	str	x11, [sp]
1000296e8:	mov	w8, #0x10000
1000296ec:	udiv	w19, w8, w24
1000296f0:	umull	x8, w24, w19
1000296f4:	add	x0, x8, #0x48
1000296f8:	bl	0x1002ba130 ; symbol stub for: _malloc
1000296fc:	cbz	x0, 0x100029a94
100029700:	mov	x9, #0x0
100029704:	str	x21, [x0, #0x10]
100029708:	ldr	x8, [x21]
10002970c:	str	x8, [x0]
100029710:	str	x0, [x21]
100029714:	str	xzr, [x0, #0x8]
100029718:	mov	w8, #0x1
10002971c:	strb	w8, [x0, #0x40]
100029720:	mov	x8, x0
100029724:	str	xzr, [x8, #0x18]!
100029728:	stp	x24, xzr, [x0, #0x20]
10002972c:	stp	xzr, x19, [x0, #0x30]
100029730:	ldr	x11, [sp]
100029734:	str	x0, [x20, x11, lsl #3]
100029738:	ldr	x19, [sp, #0x18]
10002973c:	b	0x100029750
100029740:	ldr	x9, [x0, #0x28]
100029744:	ldr	x10, [x0, #0x38]
100029748:	cmp	x9, x10
10002974c:	b.eq	0x100029a94
100029750:	madd	x10, x9, x24, x0
100029754:	add	x9, x9, #0x1
100029758:	str	x9, [x0, #0x28]
10002975c:	add	x24, x10, #0x48
100029760:	stp	x0, xzr, [x24]
100029764:	str	x25, [x24, #0x10]
100029768:	ldr	x9, [x0, #0x30]
10002976c:	add	x9, x9, #0x1
100029770:	str	x9, [x0, #0x30]
100029774:	ldr	x8, [x8]
100029778:	cbnz	x8, 0x10002979c
10002977c:	ldr	x8, [x0, #0x28]
100029780:	ldr	x9, [x0, #0x38]
100029784:	cmp	x8, x9
100029788:	b.ne	0x10002979c
10002978c:	ldr	x8, [x0, #0x8]
100029790:	str	x8, [x20, x11, lsl #3]
100029794:	str	xzr, [x0, #0x8]
100029798:	strb	wzr, [x0, #0x40]
10002979c:	mov	w0, #0x20
1000297a0:	bl	0x1002ba130 ; symbol stub for: _malloc
1000297a4:	cbz	x0, 0x100029a90
1000297a8:	mov	x25, x0
1000297ac:	add	x2, x24, #0x20
1000297b0:	ldr	x20, [sp, #0x10]
1000297b4:	add	x21, x2, x20
1000297b8:	ldrb	w8, [sp, #0x30]
1000297bc:	cmp	w8, #0x1
1000297c0:	b.ne	0x100029850
1000297c4:	ldrsw	x8, [x26, #0x18]
1000297c8:	lsl	x9, x8, #3
1000297cc:	add	x27, x21, x9
1000297d0:	stp	x21, x2, [x25, #0x8]
1000297d4:	str	w8, [x25, #0x18]
1000297d8:	mov	w8, #0x1
1000297dc:	strb	w8, [x25, #0x1c]
1000297e0:	str	x27, [x25]
1000297e4:	ldr	x1, [x26]
1000297e8:	ldr	x8, [sp, #0x8]
1000297ec:	sub	x2, x8, x9
1000297f0:	mov	x0, x27
1000297f4:	bl	0x1002ba154 ; symbol stub for: _memcpy
1000297f8:	ldr	w8, [x26, #0x18]
1000297fc:	cmp	w8, #0x1
100029800:	b.lt	0x100029868
100029804:	mov	x11, x26
100029808:	ldr	x9, [x11, #0x8]!
10002980c:	cmp	w8, #0xc
100029810:	b.hs	0x1000299f8
100029814:	mov	x10, #0x0
100029818:	sub	x8, x8, x10
10002981c:	lsl	x11, x10, #3
100029820:	add	x10, x20, x11
100029824:	add	x10, x10, x24
100029828:	add	x10, x10, #0x20
10002982c:	add	x9, x9, x11
100029830:	ldr	x11, [x9], #0x8
100029834:	ldr	x12, [x26]
100029838:	sub	x11, x11, x12
10002983c:	add	x11, x27, x11
100029840:	str	x11, [x10], #0x8
100029844:	subs	x8, x8, #0x1
100029848:	b.ne	0x100029830
10002984c:	b	0x100029868
100029850:	mov	x0, x25
100029854:	mov	x1, x21
100029858:	mov	x3, x28
10002985c:	mov	x4, x27
100029860:	mov	x5, x23
100029864:	bl	_struct_carrier_initialize
100029868:	str	x25, [x19, #0x10]
10002986c:	cmp	w23, #0x1
100029870:	b.lt	0x1000299bc
100029874:	str	x24, [sp, #0x10]
100029878:	ldr	x0, [x25, #0x10]
10002987c:	ubfiz	x2, x23, #5, #32
100029880:	mov	x1, x22
100029884:	bl	0x1002ba154 ; symbol stub for: _memcpy
100029888:	mov	w27, #0x1
10002988c:	mov	x28, #0x0
100029890:	ubfiz	x19, x23, #5, #32
100029894:	adrp	x24, 658 ; 0x1002bb000
100029898:	add	x24, x24, #0xe39 ; literal pool for: ""
10002989c:	b	0x1000298e0
1000298a0:	ldr	x9, [x25, #0x10]
1000298a4:	add	x20, x9, x28
1000298a8:	ldp	x21, x0, [x8, #0x10]
1000298ac:	mov	w1, #0x0
1000298b0:	bl	_payload_signature
1000298b4:	mov	x23, x0
1000298b8:	mov	x0, x21
1000298bc:	bl	0x1002ba5b0 ; symbol stub for: _strdup
1000298c0:	mov	w8, #0x9
1000298c4:	str	w8, [x20]
1000298c8:	strh	wzr, [x20, #0x4]
1000298cc:	strb	wzr, [x20, #0x6]
1000298d0:	stp	x0, x23, [x20, #0x10]
1000298d4:	add	x28, x28, #0x20
1000298d8:	cmp	x19, x28
1000298dc:	b.eq	0x1000299b8
1000298e0:	add	x8, x22, x28
1000298e4:	ldr	w9, [x8]
1000298e8:	cmp	w9, #0x9
1000298ec:	b.eq	0x1000298a0
1000298f0:	cmp	w9, #0x6
1000298f4:	b.eq	0x100029940
1000298f8:	cmp	w9, #0x3
1000298fc:	b.ne	0x10002997c
100029900:	add	x8, x22, x28
100029904:	ldr	x8, [x8, #0x10]
100029908:	cmp	x8, #0x0
10002990c:	csel	x23, x24, x8, eq
100029910:	ldr	x20, [x25, #0x10]
100029914:	mov	x0, x23
100029918:	bl	0x1002ba5c8 ; symbol stub for: _strlen
10002991c:	mov	x26, x0
100029920:	bl	_gc_alloc_string
100029924:	cbz	x0, 0x100029994
100029928:	mov	x21, x0
10002992c:	mov	x1, x23
100029930:	mov	x2, x26
100029934:	bl	0x1002ba154 ; symbol stub for: _memcpy
100029938:	strb	wzr, [x21, x26]
10002993c:	b	0x10002999c
100029940:	add	x9, x22, x28
100029944:	ldr	x7, [x9, #0x10]
100029948:	cbz	x7, 0x10002997c
10002994c:	ldr	x8, [x25, #0x10]
100029950:	add	x20, x8, x28
100029954:	ldp	x2, x3, [x7]
100029958:	ldr	x4, [x7, #0x10]
10002995c:	ldr	w5, [x7, #0x18]
100029960:	add	x0, sp, #0x30
100029964:	ldr	x1, [sp, #0x28]
100029968:	ldr	w6, [sp, #0x24]
10002996c:	bl	_create_struct_owned_impl
100029970:	ldp	q0, q1, [sp, #0x30]
100029974:	stp	q0, q1, [x20]
100029978:	b	0x1000298d4
10002997c:	tbnz	w27, #0x0, 0x1000298d4
100029980:	ldr	x9, [x25, #0x10]
100029984:	add	x9, x9, x28
100029988:	ldp	q0, q1, [x8]
10002998c:	stp	q0, q1, [x9]
100029990:	b	0x1000298d4
100029994:	bl	_gc_alloc_string
100029998:	mov	x21, x0
10002999c:	add	x8, x20, x28
1000299a0:	mov	w9, #0x3
1000299a4:	str	w9, [x8]
1000299a8:	strh	wzr, [x8, #0x4]
1000299ac:	strb	wzr, [x8, #0x6]
1000299b0:	str	x21, [x8, #0x10]
1000299b4:	b	0x1000298d4
1000299b8:	ldp	x24, x19, [sp, #0x10]
1000299bc:	ldp	q0, q1, [x19]
1000299c0:	stp	q0, q1, [sp, #0x30]
1000299c4:	add	x1, sp, #0x30
1000299c8:	ldr	x0, [sp, #0x28]
1000299cc:	mov	w2, #0x1
1000299d0:	mov	x3, x24
1000299d4:	bl	_env_journal_record_storage
1000299d8:	ldp	x29, x30, [sp, #0xa0]
1000299dc:	ldp	x20, x19, [sp, #0x90]
1000299e0:	ldp	x22, x21, [sp, #0x80]
1000299e4:	ldp	x24, x23, [sp, #0x70]
1000299e8:	ldp	x26, x25, [sp, #0x60]
1000299ec:	ldp	x28, x27, [sp, #0x50]
1000299f0:	add	sp, sp, #0xb0
1000299f4:	ret
1000299f8:	mov	x10, #0x0
1000299fc:	lsl	x12, x8, #3
100029a00:	add	x13, x24, x20
100029a04:	add	x13, x13, x12
100029a08:	add	x13, x13, #0x20
100029a0c:	add	x12, x9, x12
100029a10:	cmp	x21, x11
100029a14:	ccmp	x26, x13, #0x2, lo
100029a18:	cset	w11, lo
100029a1c:	cmp	x9, x13
100029a20:	ccmp	x21, x12, #0x2, lo
100029a24:	b.lo	0x100029818
100029a28:	tbnz	w11, #0x0, 0x100029818
100029a2c:	and	x10, x8, #0x7ffffff8
100029a30:	ld1r.2d	{ v0 }, [x26]
100029a34:	add	x11, x9, #0x20
100029a38:	add	x12, x20, x24
100029a3c:	add	x12, x12, #0x30
100029a40:	dup.2d	v1, x27
100029a44:	mov	x13, x10
100029a48:	ldp	q2, q3, [x11, #-0x20]
100029a4c:	ldp	q4, q5, [x11], #0x40
100029a50:	sub.2d	v2, v2, v0
100029a54:	sub.2d	v3, v3, v0
100029a58:	sub.2d	v4, v4, v0
100029a5c:	sub.2d	v5, v5, v0
100029a60:	add.2d	v2, v1, v2
100029a64:	add.2d	v3, v1, v3
100029a68:	add.2d	v4, v1, v4
100029a6c:	add.2d	v5, v1, v5
100029a70:	stp	q2, q3, [x12, #-0x10]
100029a74:	stp	q4, q5, [x12, #0x10]
100029a78:	add	x12, x12, #0x40
100029a7c:	subs	x13, x13, #0x8
100029a80:	b.ne	0x100029a48
100029a84:	cmp	x10, x8
100029a88:	b.ne	0x100029818
100029a8c:	b	0x100029868
100029a90:	bl	_struct_carrier_allocation_failure
100029a94:	bl	_journal_failure
