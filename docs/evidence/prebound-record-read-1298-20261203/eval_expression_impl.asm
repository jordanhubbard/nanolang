/home/jkh/.local/share/fleet-migration/puck-volume/nanolang/tmp/approved-claude-reviews-20261203/symbol-lookup-body-analysis/nanoc_c.data:
(__TEXT,__text) section
_eval_expression_impl:
100032d30:	stp	d9, d8, [sp, #-0x70]!
100032d34:	stp	x28, x27, [sp, #0x10]
100032d38:	stp	x26, x25, [sp, #0x20]
100032d3c:	stp	x24, x23, [sp, #0x30]
100032d40:	stp	x22, x21, [sp, #0x40]
100032d44:	stp	x20, x19, [sp, #0x50]
100032d48:	stp	x29, x30, [sp, #0x60]
100032d4c:	add	x29, sp, #0x60
100032d50:	sub	sp, sp, #0x200
100032d54:	mov	x28, x0
100032d58:	adrp	x8, 841 ; 0x10037b000
100032d5c:	ldr	x8, [x8, #0x678] ; literal pool symbol address: ___stack_chk_guard
100032d60:	ldr	x8, [x8]
100032d64:	stur	x8, [x29, #-0x70]
100032d68:	cbz	x1, 0x100034878
100032d6c:	mov	x21, x1
100032d70:	ldr	w8, [x1]
100032d74:	cmp	w8, #0x2e
100032d78:	b.hi	0x100034878
100032d7c:	mov	x20, x2
100032d80:	adrp	x9, 788 ; 0x100346000
100032d84:	add	x9, x9, #0x8e
100032d88:	adr	x10, #16
100032d8c:	ldrh	w11, [x9, x8, lsl #1]
100032d90:	add	x10, x10, x11, lsl #2
100032d94:	br	x10
100032d98:	ldr	x0, [x21, #0x50]
100032d9c:	ldur	x8, [x29, #-0x70]
100032da0:	adrp	x9, 841 ; 0x10037b000
100032da4:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100032da8:	ldr	x9, [x9]
100032dac:	cmp	x9, x8
100032db0:	b.ne	0x100036a68
100032db4:	mov	x8, x28
100032db8:	add	sp, sp, #0x200
100032dbc:	ldp	x29, x30, [sp, #0x60]
100032dc0:	ldp	x20, x19, [sp, #0x50]
100032dc4:	ldp	x22, x21, [sp, #0x40]
100032dc8:	ldp	x24, x23, [sp, #0x30]
100032dcc:	ldp	x26, x25, [sp, #0x20]
100032dd0:	ldp	x28, x27, [sp, #0x10]
100032dd4:	ldp	d9, d8, [sp], #0x70
100032dd8:	b	_create_int
100032ddc:	ldrsw	x22, [x21, #0x58]
100032de0:	tbnz	w22, #0x1f, 0x100036adc
100032de4:	mov	w24, w22
100032de8:	cbz	w24, 0x100033e68
100032dec:	ldr	x8, [x21, #0x50]
100032df0:	cbz	x8, 0x100036adc
100032df4:	mov	x9, x24
100032df8:	ldr	x10, [x8], #0x8
100032dfc:	cbz	x10, 0x100036a6c
100032e00:	subs	x9, x9, #0x1
100032e04:	b.ne	0x100032df8
100032e08:	lsl	x0, x22, #5
100032e0c:	bl	0x1002ba130 ; symbol stub for: _malloc
100032e10:	cbz	x0, 0x100036ae4
100032e14:	mov	x23, x0
100032e18:	mov	x25, #0x0
100032e1c:	mov	x19, x0
100032e20:	ldr	x8, [x21, #0x50]
100032e24:	ldr	x1, [x8, x25, lsl #3]
100032e28:	add	x0, sp, #0xd0
100032e2c:	mov	x2, x20
100032e30:	mov	x3, #0x0
100032e34:	bl	_eval_expression_with_record_origin
100032e38:	ldp	q0, q1, [sp, #0xd0]
100032e3c:	stp	q0, q1, [x19]
100032e40:	ldrb	w8, [x19, #0x4]
100032e44:	cmp	w8, #0x1
100032e48:	b.eq	0x100033f54
100032e4c:	add	x25, x25, #0x1
100032e50:	add	x19, x19, #0x20
100032e54:	cmp	x24, x25
100032e58:	b.ne	0x100032e20
100032e5c:	mov	x0, x28
100032e60:	mov	x1, x23
100032e64:	mov	x2, x24
100032e68:	bl	_eval_create_tuple
100032e6c:	mov	x0, x20
100032e70:	bl	_env_carrier_enabled
100032e74:	cbz	w0, 0x100034464
100032e78:	add	x8, x22, x22, lsl #2
100032e7c:	lsl	x0, x8, #3
100032e80:	bl	0x1002ba130 ; symbol stub for: _malloc
100032e84:	cbz	x0, 0x100036aec
100032e88:	mov	x25, x0
100032e8c:	mov	x3, #0x0
100032e90:	ldr	x8, [x21, #0x50]
100032e94:	mov	w9, #0x28
100032e98:	mov	w10, #0x1
100032e9c:	mov	x11, x23
100032ea0:	b	0x100032eb0
100032ea4:	add	x11, x11, #0x20
100032ea8:	subs	x24, x24, #0x1
100032eac:	b.eq	0x100034444
100032eb0:	ldr	x12, [x8], #0x8
100032eb4:	ldrb	w12, [x12, #0x29]
100032eb8:	cmp	w12, #0x1
100032ebc:	b.ne	0x100032ea4
100032ec0:	ldp	q0, q1, [x11]
100032ec4:	madd	x12, x3, x9, x25
100032ec8:	add	x3, x3, #0x1
100032ecc:	stp	q0, q1, [x12]
100032ed0:	strb	w10, [x12, #0x20]
100032ed4:	stur	wzr, [x12, #0x21]
100032ed8:	str	wzr, [x12, #0x24]
100032edc:	b	0x100032ea4
100032ee0:	ldr	w8, [x21, #0x60]
100032ee4:	cmp	w8, #0x1
100032ee8:	b.lt	0x100033b4c
100032eec:	ldr	x9, [x21, #0x58]
100032ef0:	cbz	x9, 0x100033b4c
100032ef4:	movi.2d	v0, #0000000000000000
100032ef8:	stur	q0, [sp, #0xf8]
100032efc:	stur	q0, [sp, #0xe8]
100032f00:	ldr	x11, [x21, #0x68]
100032f04:	ldr	q0, [x21, #0x70]
100032f08:	str	q0, [sp, #0xf0]
100032f0c:	ldr	x10, [x21, #0x80]
100032f10:	str	x9, [sp, #0xd0]
100032f14:	stp	x10, x11, [sp, #0xd8]
100032f18:	str	w8, [sp, #0x100]
100032f1c:	stp	xzr, x20, [sp, #0x108]
100032f20:	adrp	x8, 2951 ; 0x100bb9000
100032f24:	ldr	x8, [x8, #0xc78]
100032f28:	b	0x1000330c4
100032f2c:	ldr	x1, [x21, #0x50]
100032f30:	ldr	w2, [x21, #0x58]
100032f34:	ldur	x8, [x29, #-0x70]
100032f38:	adrp	x9, 841 ; 0x10037b000
100032f3c:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100032f40:	ldr	x9, [x9]
100032f44:	cmp	x9, x8
100032f48:	b.ne	0x100036a68
100032f4c:	mov	x0, x28
100032f50:	mov	x3, x20
100032f54:	add	sp, sp, #0x200
100032f58:	ldp	x29, x30, [sp, #0x60]
100032f5c:	ldp	x20, x19, [sp, #0x50]
100032f60:	ldp	x22, x21, [sp, #0x40]
100032f64:	ldp	x24, x23, [sp, #0x30]
100032f68:	ldp	x26, x25, [sp, #0x20]
100032f6c:	ldp	x28, x27, [sp, #0x10]
100032f70:	ldp	d9, d8, [sp], #0x70
100032f74:	b	_eval_scoped_block
100032f78:	mov	w8, #-0x1
100032f7c:	str	w8, [sp, #0xb0]
100032f80:	ldp	x0, x1, [x21, #0x50]
100032f84:	add	x2, sp, #0xb0
100032f88:	bl	_nl_effect_find_handler
100032f8c:	ldr	w8, [sp, #0xb0]
100032f90:	cbz	x0, 0x100033b80
100032f94:	tbnz	w8, #0x1f, 0x100033b80
100032f98:	mov	x22, x0
100032f9c:	ldr	x9, [x0, #0x18]
100032fa0:	cbz	x9, 0x10003426c
100032fa4:	ldr	x26, [x9, w8, uxtw #3]
100032fa8:	ldr	x9, [x22, #0x28]
100032fac:	cbnz	x9, 0x100034278
100032fb0:	cbz	x26, 0x100034d30
100032fb4:	ldrb	w8, [x26]
100032fb8:	cmp	w8, #0x0
100032fbc:	cset	w24, ne
100032fc0:	b	0x10003427c
100032fc4:	ldr	x1, [x21, #0x50]
100032fc8:	add	x0, sp, #0xd0
100032fcc:	mov	x2, x20
100032fd0:	mov	x3, #0x0
100032fd4:	bl	_eval_expression_with_record_origin
100032fd8:	ldrb	w8, [sp, #0xd4]
100032fdc:	cmp	w8, #0x1
100032fe0:	b.eq	0x100033b44
100032fe4:	ldr	w9, [sp, #0xd0]
100032fe8:	ldr	x8, [sp, #0xe0]
100032fec:	cmp	w9, #0x1
100032ff0:	b.le	0x10003410c
100032ff4:	cmp	w9, #0xe
100032ff8:	b.eq	0x100034410
100032ffc:	cmp	w9, #0xc
100033000:	b.eq	0x100034120
100033004:	cmp	w9, #0x2
100033008:	b.ne	0x100034414
10003300c:	tbz	w8, #0x0, 0x100034120
100033010:	b	0x100034414
100033014:	ldr	d0, [x21, #0x50]
100033018:	ldur	x8, [x29, #-0x70]
10003301c:	adrp	x9, 840 ; 0x10037b000
100033020:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100033024:	ldr	x9, [x9]
100033028:	cmp	x9, x8
10003302c:	b.ne	0x100036a68
100033030:	mov	x8, x28
100033034:	add	sp, sp, #0x200
100033038:	ldp	x29, x30, [sp, #0x60]
10003303c:	ldp	x20, x19, [sp, #0x50]
100033040:	ldp	x22, x21, [sp, #0x40]
100033044:	ldp	x24, x23, [sp, #0x30]
100033048:	ldp	x26, x25, [sp, #0x20]
10003304c:	ldp	x28, x27, [sp, #0x10]
100033050:	ldp	d9, d8, [sp], #0x70
100033054:	b	_create_float
100033058:	ldrb	w0, [x21, #0x50]
10003305c:	ldur	x8, [x29, #-0x70]
100033060:	adrp	x9, 840 ; 0x10037b000
100033064:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100033068:	ldr	x9, [x9]
10003306c:	cmp	x9, x8
100033070:	b.ne	0x100036a68
100033074:	mov	x8, x28
100033078:	add	sp, sp, #0x200
10003307c:	ldp	x29, x30, [sp, #0x60]
100033080:	ldp	x20, x19, [sp, #0x50]
100033084:	ldp	x22, x21, [sp, #0x40]
100033088:	ldp	x24, x23, [sp, #0x30]
10003308c:	ldp	x26, x25, [sp, #0x20]
100033090:	ldp	x28, x27, [sp, #0x10]
100033094:	ldp	d9, d8, [sp], #0x70
100033098:	b	_create_bool
10003309c:	movi.2d	v0, #0000000000000000
1000330a0:	stp	q0, q0, [sp, #0xf0]
1000330a4:	ldur	q0, [x21, #0x68]
1000330a8:	ldur	q1, [x21, #0x58]
1000330ac:	stp	q1, q0, [sp, #0xd0]
1000330b0:	ldr	w8, [x21, #0x78]
1000330b4:	str	w8, [sp, #0x100]
1000330b8:	adrp	x8, 2950 ; 0x100bb9000
1000330bc:	ldr	x8, [x8, #0xc78]
1000330c0:	str	x20, [sp, #0x110]
1000330c4:	str	x8, [sp, #0x118]
1000330c8:	add	x0, sp, #0xd0
1000330cc:	bl	_nl_effect_frame_push
1000330d0:	ldr	x1, [x21, #0x50]
1000330d4:	mov	x0, x28
1000330d8:	mov	x2, x20
1000330dc:	mov	x3, #0x0
1000330e0:	bl	_eval_expression_with_record_origin
1000330e4:	bl	_nl_effect_frame_pop
1000330e8:	b	0x100034dd0
1000330ec:	ldr	x1, [x21, #0x50]
1000330f0:	cbz	x1, 0x100033d5c
1000330f4:	add	x0, sp, #0xd0
1000330f8:	mov	x2, x20
1000330fc:	mov	x3, #0x0
100033100:	bl	_eval_expression_with_record_origin
100033104:	b	0x100033d64
100033108:	ldr	x1, [x21, #0x50]
10003310c:	add	x0, sp, #0xd0
100033110:	mov	x2, x20
100033114:	mov	x3, #0x0
100033118:	bl	_eval_expression_with_record_origin
10003311c:	ldrb	w8, [sp, #0xd4]
100033120:	cmp	w8, #0x1
100033124:	b.eq	0x100033b44
100033128:	ldr	w8, [sp, #0xd0]
10003312c:	cmp	w8, #0xa
100033130:	b.ne	0x100033f94
100033134:	ldr	w8, [x21, #0x58]
100033138:	ldr	x10, [sp, #0xe0]
10003313c:	ldr	w9, [x10, #0x8]
100033140:	tbnz	w8, #0x1f, 0x100034564
100033144:	cmp	w8, w9
100033148:	b.ge	0x100034564
10003314c:	ldr	x9, [x10]
100033150:	add	x8, x9, x8, lsl #5
100033154:	ldr	q0, [x8]
100033158:	str	q0, [sp, #0xb0]
10003315c:	ldr	q0, [x8, #0x10]
100033160:	str	q0, [sp, #0xc0]
100033164:	b	0x100033330
100033168:	ldr	x1, [x21, #0x20]
10003316c:	cbz	x1, 0x100033d8c
100033170:	mov	x0, x20
100033174:	bl	_env_get_declared_global
100033178:	b	0x100034328
10003317c:	ldr	w8, [x21, #0x60]
100033180:	cmp	w8, #0x1
100033184:	b.lt	0x100033b68
100033188:	mov	x19, #0x0
10003318c:	b	0x1000331a4
100033190:	cbnz	x8, 0x10003320c
100033194:	add	x19, x19, #0x1
100033198:	ldrsw	x8, [x21, #0x60]
10003319c:	cmp	x19, x8
1000331a0:	b.ge	0x100033b68
1000331a4:	ldr	x8, [x21, #0x50]
1000331a8:	ldr	x1, [x8, x19, lsl #3]
1000331ac:	add	x0, sp, #0xd0
1000331b0:	mov	x2, x20
1000331b4:	mov	x3, #0x0
1000331b8:	bl	_eval_expression_with_record_origin
1000331bc:	ldrb	w8, [sp, #0xd4]
1000331c0:	cmp	w8, #0x1
1000331c4:	b.eq	0x100033b44
1000331c8:	ldr	w9, [sp, #0xd0]
1000331cc:	ldr	x8, [sp, #0xe0]
1000331d0:	cmp	w9, #0x1
1000331d4:	b.le	0x1000331f8
1000331d8:	cmp	w9, #0xe
1000331dc:	b.eq	0x100033190
1000331e0:	cmp	w9, #0xc
1000331e4:	b.eq	0x100033194
1000331e8:	cmp	w9, #0x2
1000331ec:	b.ne	0x10003320c
1000331f0:	tbz	w8, #0x0, 0x100033194
1000331f4:	b	0x10003320c
1000331f8:	cbz	w9, 0x100033190
1000331fc:	cmp	w9, #0x1
100033200:	b.ne	0x10003320c
100033204:	tst	x8, #0x7fffffffffffffff
100033208:	b.eq	0x100033194
10003320c:	ldr	x8, [x21, #0x58]
100033210:	ldr	x1, [x8, x19, lsl #3]
100033214:	b	0x100033b6c
100033218:	ldr	x20, [x21, #0x50]
10003321c:	mov	x0, x20
100033220:	bl	0x1002ba5c8 ; symbol stub for: _strlen
100033224:	mov	x21, x0
100033228:	add	x0, x0, #0x1
10003322c:	bl	0x1002ba130 ; symbol stub for: _malloc
100033230:	cbz	x0, 0x100034080
100033234:	cbz	x21, 0x100034078
100033238:	mov	x12, #0x0
10003323c:	mov	x9, #0x0
100033240:	mov	w8, #0x5c
100033244:	b	0x100033268
100033248:	mov	w11, #0x5c
10003324c:	mov	x10, x12
100033250:	add	x13, x9, #0x1
100033254:	strb	w11, [x0, x9]
100033258:	add	x12, x10, #0x1
10003325c:	mov	x9, x13
100033260:	cmp	x12, x21
100033264:	b.hs	0x10003407c
100033268:	ldrb	w11, [x20, x12]
10003326c:	cmp	w11, #0x5c
100033270:	b.ne	0x10003324c
100033274:	add	x10, x12, #0x1
100033278:	cmp	x10, x21
10003327c:	b.hs	0x100033248
100033280:	ldrb	w11, [x20, x10]
100033284:	cmp	w11, #0x5b
100033288:	b.le	0x1000332ac
10003328c:	cmp	w11, #0x71
100033290:	b.gt	0x1000332cc
100033294:	cmp	w11, #0x5c
100033298:	b.eq	0x100033250
10003329c:	cmp	w11, #0x6e
1000332a0:	b.ne	0x1000332e4
1000332a4:	mov	w11, #0xa
1000332a8:	b	0x100033250
1000332ac:	cmp	w11, #0x22
1000332b0:	b.eq	0x100033250
1000332b4:	cmp	w11, #0x27
1000332b8:	b.eq	0x100033250
1000332bc:	cmp	w11, #0x30
1000332c0:	b.ne	0x1000332e4
1000332c4:	mov	w11, #0x0
1000332c8:	b	0x100033250
1000332cc:	cmp	w11, #0x74
1000332d0:	b.eq	0x1000332f0
1000332d4:	cmp	w11, #0x72
1000332d8:	b.ne	0x1000332e4
1000332dc:	mov	w11, #0xd
1000332e0:	b	0x100033250
1000332e4:	strb	w8, [x0, x9]
1000332e8:	add	x9, x9, #0x1
1000332ec:	b	0x100033250
1000332f0:	mov	w11, #0x9
1000332f4:	b	0x100033250
1000332f8:	ldr	x1, [x21, #0x50]
1000332fc:	add	x0, sp, #0xd0
100033300:	mov	x2, x20
100033304:	mov	x3, #0x0
100033308:	bl	_eval_expression_with_record_origin
10003330c:	ldrb	w8, [sp, #0xd4]
100033310:	cmp	w8, #0x1
100033314:	b.eq	0x100033b44
100033318:	ldr	w8, [sp, #0xd0]
10003331c:	cmp	w8, #0xb
100033320:	b.ne	0x100033b44
100033324:	ldr	w0, [sp, #0xe0]
100033328:	add	x8, sp, #0xb0
10003332c:	bl	_nano_coro_await_id
100033330:	add	x1, sp, #0xb0
100033334:	mov	x0, x28
100033338:	bl	_eval_copy_projected_value
10003333c:	b	0x100034dd0
100033340:	ldr	w22, [x21, #0x50]
100033344:	ldr	w23, [x21, #0x60]
100033348:	cmp	w22, #0x4d
10003334c:	b.ne	0x100033bc4
100033350:	cmp	w23, #0x1
100033354:	b.ne	0x100033fb4
100033358:	ldr	x8, [x21, #0x58]
10003335c:	ldr	x1, [x8]
100033360:	b	0x100033ad8
100033364:	ldr	w8, [x21, #0x50]
100033368:	cbz	w8, 0x100033d9c
10003336c:	ldr	x8, [x21, #0x68]
100033370:	ldr	x1, [x8]
100033374:	ldur	x8, [x29, #-0x70]
100033378:	adrp	x9, 840 ; 0x10037b000
10003337c:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100033380:	ldr	x9, [x9]
100033384:	cmp	x9, x8
100033388:	b.eq	0x100033edc
10003338c:	b	0x100036a68
100033390:	ldr	x25, [x21, #0x50]
100033394:	ldr	w8, [x21, #0x68]
100033398:	str	x8, [sp, #0x88]
10003339c:	sxtw	x24, w8
1000333a0:	cbz	x25, 0x100033b20
1000333a4:	mov	x0, x25
1000333a8:	mov	w1, #0x2e
1000333ac:	bl	0x1002ba580 ; symbol stub for: _strchr
1000333b0:	cbz	x0, 0x100033b20
1000333b4:	subs	x23, x0, x25
1000333b8:	b.eq	0x100033b20
1000333bc:	cmp	x23, #0xff
1000333c0:	b.hi	0x100033b20
1000333c4:	add	x22, sp, #0xd0
1000333c8:	mov	x19, x0
1000333cc:	add	x0, sp, #0xd0
1000333d0:	mov	x1, x25
1000333d4:	mov	x2, x23
1000333d8:	mov	w3, #0x100
1000333dc:	bl	0x1002b9c8c ; symbol stub for: ___memcpy_chk
1000333e0:	strb	wzr, [x22, x23]
1000333e4:	add	x1, sp, #0xd0
1000333e8:	mov	x0, x20
1000333ec:	bl	_env_get_union
1000333f0:	cbz	x0, 0x100033b20
1000333f4:	mov	x23, x0
1000333f8:	add	x22, x19, #0x1
1000333fc:	add	x19, sp, #0xd0
100033400:	add	x1, sp, #0xd0
100033404:	mov	x0, x20
100033408:	mov	x2, x22
10003340c:	bl	_env_get_union_variant_index
100033410:	tbnz	w0, #0x1f, 0x100034d10
100033414:	ldr	x8, [x23, #0x20]
100033418:	ldr	w8, [x8, w0, uxtw #2]
10003341c:	ldr	x9, [sp, #0x88]
100033420:	cmp	w9, w8
100033424:	b.ne	0x100034d38
100033428:	mov	x26, x0
10003342c:	cmp	w24, #0x1
100033430:	b.lt	0x100035360
100033434:	ldr	x8, [sp, #0x88]
100033438:	lsl	x0, x8, #5
10003343c:	bl	0x1002ba130 ; symbol stub for: _malloc
100033440:	mov	x25, x0
100033444:	mov	x23, #0x0
100033448:	mov	x19, x0
10003344c:	ldr	x8, [x21, #0x60]
100033450:	ldr	x1, [x8, x23, lsl #3]
100033454:	add	x0, sp, #0xb0
100033458:	mov	x2, x20
10003345c:	mov	x3, #0x0
100033460:	bl	_eval_expression_with_record_origin
100033464:	ldp	q0, q1, [sp, #0xb0]
100033468:	stp	q0, q1, [x19]
10003346c:	ldrb	w8, [x19, #0x4]
100033470:	cmp	w8, #0x1
100033474:	b.eq	0x100035528
100033478:	add	x23, x23, #0x1
10003347c:	add	x19, x19, #0x20
100033480:	ldr	x8, [sp, #0x88]
100033484:	cmp	x8, x23
100033488:	b.ne	0x10003344c
10003348c:	b	0x100035364
100033490:	ldr	x1, [x21, #0x20]
100033494:	cbz	x1, 0x100033de4
100033498:	mov	x0, x20
10003349c:	bl	_env_get_declared_global
1000334a0:	cbz	x0, 0x100034878
1000334a4:	ldp	q0, q1, [x0, #0x30]
1000334a8:	b	0x10003434c
1000334ac:	ldr	w22, [x21, #0x58]
1000334b0:	cbz	w22, 0x100033e28
1000334b4:	ldr	x8, [x21, #0x50]
1000334b8:	ldr	x1, [x8]
1000334bc:	add	x0, sp, #0xd0
1000334c0:	mov	x2, x20
1000334c4:	mov	x3, #0x0
1000334c8:	bl	_eval_expression_with_record_origin
1000334cc:	ldrb	w8, [sp, #0xd4]
1000334d0:	cmp	w8, #0x1
1000334d4:	b.eq	0x100033b44
1000334d8:	ldr	w8, [sp, #0xd0]
1000334dc:	mov	w9, #0x4
1000334e0:	cmp	w8, #0x5
1000334e4:	csel	w23, w9, w8, eq
1000334e8:	add	x0, sp, #0xb0
1000334ec:	mov	x1, x23
1000334f0:	mov	x2, x22
1000334f4:	mov	x3, x22
1000334f8:	bl	_eval_create_array
1000334fc:	ldr	w8, [x21, #0x5c]
100033500:	cmp	w8, #0x1
100033504:	cset	w8, eq
100033508:	ldr	x0, [sp, #0xc0]
10003350c:	strb	w8, [x0, #0x18]
100033510:	cmp	w22, #0x1
100033514:	b.lt	0x1000347a4
100033518:	ldp	q0, q1, [sp, #0xd0]
10003351c:	stp	q0, q1, [x28]
100033520:	ldrb	w8, [x28, #0x4]
100033524:	tbz	w8, #0x0, 0x100034770
100033528:	mov	w24, #0x0
10003352c:	b	0x100035280
100033530:	ldp	x24, x25, [x21, #0x50]
100033534:	ldr	w22, [x21, #0x68]
100033538:	mov	x0, x24
10003353c:	bl	0x1002ba5c8 ; symbol stub for: _strlen
100033540:	mov	x23, x0
100033544:	mov	x0, x25
100033548:	bl	0x1002ba5c8 ; symbol stub for: _strlen
10003354c:	add	x19, x23, x0
100033550:	add	x0, x19, #0x2
100033554:	bl	0x1002ba130 ; symbol stub for: _malloc
100033558:	mov	x23, x0
10003355c:	stp	x24, x25, [sp]
100033560:	adrp	x2, 654 ; 0x1002c1000
100033564:	add	x2, x2, #0x881 ; literal pool for: "%s.%s"
100033568:	add	x1, x19, #0x2
10003356c:	bl	0x1002ba514 ; symbol stub for: _snprintf
100033570:	ldr	x1, [x21, #0x20]
100033574:	cbz	x1, 0x1000335ac
100033578:	mov	x0, x20
10003357c:	bl	_env_get_declared_global
100033580:	mov	x24, x0
100033584:	mov	x0, x23
100033588:	bl	0x1002ba004 ; symbol stub for: _free
10003358c:	cbz	x24, 0x100033c30
100033590:	ldr	w8, [x24, #0x30]
100033594:	cmp	w8, #0x9
100033598:	b.ne	0x100033c30
10003359c:	ldr	x0, [x24, #0x40]
1000335a0:	bl	0x1002ba5b0 ; symbol stub for: _strdup
1000335a4:	mov	x23, x0
1000335a8:	cbz	x0, 0x1000347bc
1000335ac:	cmp	w22, #0x1
1000335b0:	b.lt	0x1000343cc
1000335b4:	lsl	x0, x22, #5
1000335b8:	bl	0x1002ba130 ; symbol stub for: _malloc
1000335bc:	mov	x24, x0
1000335c0:	mov	x25, #0x0
1000335c4:	mov	x19, x0
1000335c8:	ldr	x8, [x21, #0x60]
1000335cc:	ldr	x1, [x8, x25, lsl #3]
1000335d0:	add	x0, sp, #0xd0
1000335d4:	mov	x2, x20
1000335d8:	mov	x3, #0x0
1000335dc:	bl	_eval_expression_with_record_origin
1000335e0:	ldp	q0, q1, [sp, #0xd0]
1000335e4:	stp	q0, q1, [x19]
1000335e8:	ldrb	w8, [x19, #0x4]
1000335ec:	cmp	w8, #0x1
1000335f0:	b.eq	0x100034428
1000335f4:	add	x25, x25, #0x1
1000335f8:	add	x19, x19, #0x20
1000335fc:	cmp	x22, x25
100033600:	b.ne	0x1000335c8
100033604:	b	0x1000343d0
100033608:	ldr	x1, [x21, #0x50]
10003360c:	add	x0, sp, #0xb0
100033610:	mov	x2, x20
100033614:	mov	x3, #0x0
100033618:	bl	_eval_expression_with_record_origin
10003361c:	ldrb	w8, [sp, #0xb4]
100033620:	tbnz	w8, #0x0, 0x1000347a4
100033624:	ldrb	w8, [sp, #0xb5]
100033628:	tbnz	w8, #0x0, 0x1000347a4
10003362c:	ldrb	w8, [sp, #0xb6]
100033630:	tbnz	w8, #0x0, 0x1000347a4
100033634:	str	x28, [sp, #0x68]
100033638:	ldr	w1, [sp, #0xb0]
10003363c:	ldr	x2, [sp, #0xc0]
100033640:	cmp	w1, #0x8
100033644:	b.ne	0x10003364c
100033648:	cbz	x2, 0x100036ae8
10003364c:	ldr	x0, [x21, #0x50]
100033650:	bl	_eval_match_owns_empty_literal
100033654:	str	w0, [sp, #0x88]
100033658:	ldr	w8, [x21, #0x58]
10003365c:	cmp	w8, #0x1
100033660:	b.lt	0x100036a70
100033664:	mov	x22, #0x0
100033668:	add	x8, sp, #0xd0
10003366c:	orr	x8, x8, #0x4
100033670:	str	x8, [sp, #0x70]
100033674:	b	0x10003368c
100033678:	str	w24, [x20, #0x10]
10003367c:	add	x22, x22, #0x1
100033680:	ldrsw	x8, [x21, #0x58]
100033684:	cmp	x22, x8
100033688:	b.ge	0x100036a70
10003368c:	ldr	x8, [x21, #0x60]
100033690:	ldr	x25, [x8, x22, lsl #3]
100033694:	cbz	x25, 0x10003367c
100033698:	ldrb	w23, [x25]
10003369c:	cmp	w23, #0x5f
1000336a0:	b.ne	0x1000336ac
1000336a4:	ldrb	w8, [x25, #0x1]
1000336a8:	cbz	w8, 0x10003384c
1000336ac:	ldr	w19, [sp, #0xb0]
1000336b0:	cmp	w19, #0x8
1000336b4:	b.ne	0x1000336fc
1000336b8:	ldr	x19, [sp, #0xc0]
1000336bc:	cbz	x19, 0x10003367c
1000336c0:	ldr	x24, [x19, #0x10]
1000336c4:	cbz	x24, 0x10003367c
1000336c8:	cmp	w23, #0x4f
1000336cc:	b.ne	0x1000337d0
1000336d0:	ldrb	w8, [x25, #0x1]
1000336d4:	cmp	w8, #0x52
1000336d8:	b.ne	0x1000337d0
1000336dc:	ldrb	w8, [x25, #0x2]
1000336e0:	cmp	w8, #0x3a
1000336e4:	b.ne	0x1000337d0
1000336e8:	add	x27, x25, #0x3
1000336ec:	mov	x0, x24
1000336f0:	bl	0x1002ba5c8 ; symbol stub for: _strlen
1000336f4:	mov	x26, x0
1000336f8:	b	0x100033790
1000336fc:	mov	x0, x25
100033700:	adrp	x1, 657 ; 0x1002c4000
100033704:	add	x1, x1, #0x4a9 ; literal pool for: "INT:"
100033708:	mov	w2, #0x4
10003370c:	bl	0x1002ba5e0 ; symbol stub for: _strncmp
100033710:	cbz	w0, 0x100033744
100033714:	cmp	w19, #0x3
100033718:	b.eq	0x100033824
10003371c:	cmp	w19, #0x2
100033720:	b.ne	0x10003367c
100033724:	ldrb	w8, [sp, #0xc0]
100033728:	cmp	w8, #0x0
10003372c:	adrp	x8, 648 ; 0x1002bb000
100033730:	add	x8, x8, #0x53d ; literal pool for: "false"
100033734:	adrp	x9, 648 ; 0x1002bb000
100033738:	add	x9, x9, #0x543 ; literal pool for: "true"
10003373c:	csel	x1, x9, x8, ne
100033740:	b	0x10003382c
100033744:	add	x0, x25, #0x4
100033748:	mov	x1, #0x0
10003374c:	mov	w2, #0xa
100033750:	bl	0x1002ba670 ; symbol stub for: _strtoll
100033754:	ldr	w8, [sp, #0xb0]
100033758:	cmp	w8, #0x1
10003375c:	b.eq	0x10003383c
100033760:	cbnz	w8, 0x10003367c
100033764:	ldr	x8, [sp, #0xc0]
100033768:	cmp	x8, x0
10003376c:	b.ne	0x10003367c
100033770:	b	0x10003384c
100033774:	mov	x0, x27
100033778:	mov	x1, x24
10003377c:	mov	x2, x26
100033780:	bl	0x1002ba5e0 ; symbol stub for: _strncmp
100033784:	cbz	w0, 0x1000337e0
100033788:	add	x27, x28, #0x1
10003378c:	cbz	x28, 0x1000337d0
100033790:	ldrb	w8, [x27]
100033794:	cbz	w8, 0x1000337d0
100033798:	mov	x0, x27
10003379c:	mov	w1, #0x3a
1000337a0:	bl	0x1002ba580 ; symbol stub for: _strchr
1000337a4:	mov	x28, x0
1000337a8:	cbz	x0, 0x1000337bc
1000337ac:	sub	x0, x28, x27
1000337b0:	cmp	x0, x26
1000337b4:	b.ne	0x100033788
1000337b8:	b	0x100033774
1000337bc:	mov	x0, x27
1000337c0:	bl	0x1002ba5c8 ; symbol stub for: _strlen
1000337c4:	cmp	x0, x26
1000337c8:	b.ne	0x100033788
1000337cc:	b	0x100033774
1000337d0:	mov	x0, x25
1000337d4:	mov	x1, x24
1000337d8:	bl	0x1002ba58c ; symbol stub for: _strcmp
1000337dc:	cbnz	w0, 0x10003367c
1000337e0:	ldr	w24, [x20, #0x10]
1000337e4:	cmp	w23, #0x5f
1000337e8:	ldr	x28, [sp, #0x68]
1000337ec:	b.ne	0x1000337fc
1000337f0:	ldrb	w8, [x25, #0x1]
1000337f4:	cbz	w8, 0x100033854
1000337f8:	ldr	x19, [sp, #0xc0]
1000337fc:	ldr	x8, [x21, #0x68]
100033800:	ldr	x25, [x8, x22, lsl #3]
100033804:	cbz	x25, 0x100033854
100033808:	ldrb	w8, [x25]
10003380c:	cmp	w8, #0x5f
100033810:	b.eq	0x100033900
100033814:	cbnz	w8, 0x100033908
100033818:	ldr	w8, [x19, #0x28]
10003381c:	cbz	w8, 0x100033854
100033820:	b	0x100036afc
100033824:	ldr	x1, [sp, #0xc0]
100033828:	cbz	x1, 0x10003367c
10003382c:	mov	x0, x25
100033830:	bl	0x1002ba58c ; symbol stub for: _strcmp
100033834:	cbnz	w0, 0x10003367c
100033838:	b	0x10003384c
10003383c:	ldr	d0, [sp, #0xc0]
100033840:	fcvtzs	x8, d0
100033844:	cmp	x0, x8
100033848:	b.ne	0x10003367c
10003384c:	ldr	w24, [x20, #0x10]
100033850:	ldr	x28, [sp, #0x68]
100033854:	ldr	x8, [x21, #0x78]
100033858:	cbz	x8, 0x100033c4c
10003385c:	ldr	x1, [x8, x22, lsl #3]
100033860:	cbz	x1, 0x100033c4c
100033864:	sub	x0, x29, #0x90
100033868:	mov	x2, x20
10003386c:	mov	x3, #0x0
100033870:	bl	_eval_expression_with_record_origin
100033874:	ldurb	w8, [x29, #-0x8c]
100033878:	tbnz	w8, #0x0, 0x100034668
10003387c:	ldurb	w8, [x29, #-0x8b]
100033880:	tbnz	w8, #0x0, 0x100034668
100033884:	ldurb	w8, [x29, #-0x8a]
100033888:	tbnz	w8, #0x0, 0x100034668
10003388c:	ldur	w8, [x29, #-0x90]
100033890:	cmp	w8, #0x2
100033894:	b.ne	0x100036aa0
100033898:	ldurb	w8, [x29, #-0x80]
10003389c:	cmp	w8, #0x1
1000338a0:	b.eq	0x100033c4c
1000338a4:	ldr	w8, [x20, #0x10]
1000338a8:	cmp	w24, w8
1000338ac:	b.ge	0x100033678
1000338b0:	sxtw	x19, w24
1000338b4:	ldr	x8, [x20]
1000338b8:	add	x9, x19, w24, sxtw #3
1000338bc:	lsl	x23, x9, #4
1000338c0:	ldr	x0, [x8, x23]
1000338c4:	bl	0x1002ba004 ; symbol stub for: _free
1000338c8:	ldr	x8, [x20]
1000338cc:	add	x8, x8, x23
1000338d0:	ldr	x0, [x8, #0x10]
1000338d4:	bl	0x1002ba004 ; symbol stub for: _free
1000338d8:	ldr	x8, [x20]
1000338dc:	add	x9, x8, x23
1000338e0:	str	xzr, [x9]
1000338e4:	str	xzr, [x9, #0x10]
1000338e8:	add	x19, x19, #0x1
1000338ec:	ldrsw	x9, [x20, #0x10]
1000338f0:	add	x23, x23, #0x90
1000338f4:	cmp	x19, x9
1000338f8:	b.lt	0x1000338c0
1000338fc:	b	0x100033678
100033900:	ldrb	w8, [x25, #0x1]
100033904:	cbz	w8, 0x100033854
100033908:	ldr	w23, [x19, #0x28]
10003390c:	cmp	w23, #0x1
100033910:	b.lt	0x1000339bc
100033914:	lsl	x0, x23, #3
100033918:	bl	0x1002ba130 ; symbol stub for: _malloc
10003391c:	mov	x26, x0
100033920:	lsl	x0, x23, #5
100033924:	bl	0x1002ba130 ; symbol stub for: _malloc
100033928:	mov	x27, x0
10003392c:	cbz	x26, 0x100036af0
100033930:	cbz	x27, 0x100036af0
100033934:	mov	x8, #0x0
100033938:	mov	x9, #0x0
10003393c:	ldr	x10, [x19, #0x18]
100033940:	ldr	x10, [x10, x9, lsl #3]
100033944:	str	x10, [x26, x9, lsl #3]
100033948:	add	x10, x27, x8
10003394c:	ldr	x11, [x19, #0x20]
100033950:	add	x11, x11, x8
100033954:	ldp	q0, q1, [x11]
100033958:	stp	q0, q1, [x10]
10003395c:	add	x9, x9, #0x1
100033960:	ldrsw	x4, [x19, #0x28]
100033964:	add	x8, x8, #0x20
100033968:	cmp	x9, x4
10003396c:	b.lt	0x10003393c
100033970:	ldr	x1, [x19]
100033974:	add	x0, sp, #0xd0
100033978:	mov	x2, x26
10003397c:	mov	x3, x27
100033980:	bl	_eval_create_struct
100033984:	ldr	w19, [sp, #0xd0]
100033988:	ldr	x23, [sp, #0x70]
10003398c:	ldr	x8, [x23]
100033990:	stur	x8, [x29, #-0x90]
100033994:	ldr	w8, [x23, #0x8]
100033998:	stur	w8, [x29, #-0x88]
10003399c:	ldr	q0, [sp, #0xe0]
1000339a0:	str	q0, [sp, #0x50]
1000339a4:	mov	x0, x26
1000339a8:	bl	0x1002ba004 ; symbol stub for: _free
1000339ac:	mov	x0, x27
1000339b0:	bl	0x1002ba004 ; symbol stub for: _free
1000339b4:	mov	x9, x23
1000339b8:	b	0x1000339e4
1000339bc:	add	x8, sp, #0xd0
1000339c0:	bl	_create_void
1000339c4:	ldr	w19, [sp, #0xd0]
1000339c8:	ldr	x9, [sp, #0x70]
1000339cc:	ldr	x8, [x9]
1000339d0:	stur	x8, [x29, #-0x90]
1000339d4:	ldr	w8, [x9, #0x8]
1000339d8:	stur	w8, [x29, #-0x88]
1000339dc:	ldr	q0, [sp, #0xe0]
1000339e0:	str	q0, [sp, #0x50]
1000339e4:	str	w19, [sp, #0xd0]
1000339e8:	ldur	x8, [x29, #-0x90]
1000339ec:	str	x8, [x9]
1000339f0:	ldur	w8, [x29, #-0x88]
1000339f4:	str	w8, [x9, #0x8]
1000339f8:	ldr	q0, [sp, #0x50]
1000339fc:	str	q0, [sp, #0xe0]
100033a00:	add	x4, sp, #0xd0
100033a04:	mov	x0, x20
100033a08:	mov	x1, x25
100033a0c:	mov	w2, #0x8
100033a10:	mov	w3, #0x0
100033a14:	bl	_eval_define_runtime_var
100033a18:	cmp	w19, #0x6
100033a1c:	b.ne	0x100033854
100033a20:	ldr	q0, [sp, #0x50]
100033a24:	fmov	x25, d0
100033a28:	mov	x0, x25
100033a2c:	bl	_discard_literal_callable_fields
100033a30:	mov	x0, x25
100033a34:	bl	_discard_literal_record
100033a38:	b	0x100033854
100033a3c:	ldp	x26, x24, [x21, #0x50]
100033a40:	mov	x0, x20
100033a44:	mov	x1, x26
100033a48:	mov	x2, x24
100033a4c:	bl	_env_get_union_variant_index
100033a50:	tbnz	w0, #0x1f, 0x100033e48
100033a54:	mov	x27, x0
100033a58:	ldr	w25, [x21, #0x60]
100033a5c:	cmp	w25, #0x1
100033a60:	b.lt	0x1000340bc
100033a64:	str	x28, [sp, #0x68]
100033a68:	lsl	x0, x25, #3
100033a6c:	bl	0x1002ba130 ; symbol stub for: _malloc
100033a70:	mov	x23, x0
100033a74:	lsl	x0, x25, #5
100033a78:	bl	0x1002ba130 ; symbol stub for: _malloc
100033a7c:	mov	x22, x0
100033a80:	mov	x28, #0x0
100033a84:	mov	x19, x0
100033a88:	ldp	x8, x9, [x21, #0x68]
100033a8c:	ldr	x8, [x8, x28, lsl #3]
100033a90:	str	x8, [x23, x28, lsl #3]
100033a94:	ldr	x1, [x9, x28, lsl #3]
100033a98:	add	x0, sp, #0xd0
100033a9c:	mov	x2, x20
100033aa0:	mov	x3, #0x0
100033aa4:	bl	_eval_expression_with_record_origin
100033aa8:	ldp	q0, q1, [sp, #0xd0]
100033aac:	stp	q0, q1, [x19]
100033ab0:	ldrb	w8, [x19, #0x4]
100033ab4:	cmp	w8, #0x1
100033ab8:	b.eq	0x100034128
100033abc:	add	x28, x28, #0x1
100033ac0:	add	x19, x19, #0x20
100033ac4:	cmp	x25, x28
100033ac8:	b.ne	0x100033a88
100033acc:	ldr	x28, [sp, #0x68]
100033ad0:	b	0x1000340c4
100033ad4:	ldr	x1, [x21, #0x50]
100033ad8:	ldp	w2, w3, [x21, #0x4]
100033adc:	ldur	x8, [x29, #-0x70]
100033ae0:	adrp	x9, 840 ; 0x10037b000
100033ae4:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100033ae8:	ldr	x9, [x9]
100033aec:	cmp	x9, x8
100033af0:	b.ne	0x100036a68
100033af4:	mov	x0, x28
100033af8:	mov	x4, x20
100033afc:	add	sp, sp, #0x200
100033b00:	ldp	x29, x30, [sp, #0x60]
100033b04:	ldp	x20, x19, [sp, #0x50]
100033b08:	ldp	x22, x21, [sp, #0x40]
100033b0c:	ldp	x24, x23, [sp, #0x30]
100033b10:	ldp	x26, x25, [sp, #0x20]
100033b14:	ldp	x28, x27, [sp, #0x10]
100033b18:	ldp	d9, d8, [sp], #0x70
100033b1c:	b	_eval_try_projection
100033b20:	ldr	x1, [x21, #0x70]
100033b24:	cbz	x1, 0x100033f0c
100033b28:	add	x0, sp, #0xd0
100033b2c:	mov	x2, x20
100033b30:	mov	x3, #0x0
100033b34:	bl	_eval_expression_with_record_origin
100033b38:	ldrb	w8, [sp, #0xd4]
100033b3c:	cmp	w8, #0x1
100033b40:	b.ne	0x100033f6c
100033b44:	ldp	q0, q1, [sp, #0xd0]
100033b48:	b	0x1000347a8
100033b4c:	adrp	x8, 840 ; 0x10037b000
100033b50:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100033b54:	ldr	x3, [x8]
100033b58:	adrp	x0, 654 ; 0x1002c1000
100033b5c:	add	x0, x0, #0xc71 ; literal pool for: "I require a resolved effect and nonempty handler clauses.\n"
100033b60:	mov	w1, #0x3a
100033b64:	b	0x100034870
100033b68:	ldr	x1, [x21, #0x68]
100033b6c:	mov	x0, x28
100033b70:	mov	x2, x20
100033b74:	mov	x3, #0x0
100033b78:	bl	_eval_expression_with_record_origin
100033b7c:	b	0x100034dd0
100033b80:	adrp	x8, 840 ; 0x10037b000
100033b84:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100033b88:	ldr	x0, [x8]
100033b8c:	adrp	x8, 647 ; 0x1002ba000
100033b90:	add	x8, x8, #0x7f7 ; literal pool for: "?"
100033b94:	ldp	x9, x10, [x21, #0x50]
100033b98:	cmp	x9, #0x0
100033b9c:	csel	x9, x8, x9, eq
100033ba0:	cmp	x10, #0x0
100033ba4:	csel	x8, x8, x10, eq
100033ba8:	ldr	w10, [x21, #0x4]
100033bac:	stp	x9, x8, [sp, #0x8]
100033bb0:	str	x10, [sp]
100033bb4:	adrp	x1, 654 ; 0x1002c1000
100033bb8:	add	x1, x1, #0xcac ; literal pool for: "Error at line %d: unhandled effect %s.%s\n"
100033bbc:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
100033bc0:	b	0x100034dc8
100033bc4:	sub	w8, w22, #0x39
100033bc8:	cmp	w8, #0x4
100033bcc:	b.hi	0x100033fd0
100033bd0:	cmp	w22, #0x3a
100033bd4:	b.ne	0x100034584
100033bd8:	cmp	w23, #0x1
100033bdc:	b.ne	0x100034584
100033be0:	ldr	x8, [x21, #0x58]
100033be4:	ldr	x1, [x8]
100033be8:	add	x0, sp, #0xd0
100033bec:	mov	x2, x20
100033bf0:	mov	x3, #0x0
100033bf4:	bl	_eval_expression_with_record_origin
100033bf8:	ldrb	w8, [sp, #0xd4]
100033bfc:	cmp	w8, #0x1
100033c00:	b.eq	0x100033b44
100033c04:	ldr	w8, [sp, #0xd0]
100033c08:	cmp	w8, #0x3
100033c0c:	b.gt	0x100034e0c
100033c10:	cbz	w8, 0x1000353c8
100033c14:	cmp	w8, #0x1
100033c18:	b.ne	0x1000353ac
100033c1c:	ldr	d0, [sp, #0xe0]
100033c20:	fneg	d0, d0
100033c24:	mov	x8, x28
100033c28:	bl	_create_float
100033c2c:	b	0x100034dd0
100033c30:	adrp	x8, 840 ; 0x10037b000
100033c34:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100033c38:	ldr	x3, [x8]
100033c3c:	adrp	x0, 654 ; 0x1002c1000
100033c40:	add	x0, x0, #0x887 ; literal pool for: "I cannot call an uninitialized global function value\n"
100033c44:	mov	w1, #0x35
100033c48:	b	0x100034870
100033c4c:	ldr	x8, [x21, #0x70]
100033c50:	ldr	x1, [x8, x22, lsl #3]
100033c54:	mov	x0, x28
100033c58:	mov	x2, x20
100033c5c:	mov	x3, #0x0
100033c60:	bl	_eval_expression_with_record_origin
100033c64:	ldr	w8, [x20, #0x10]
100033c68:	cmp	w24, w8
100033c6c:	b.ge	0x100033cbc
100033c70:	sxtw	x19, w24
100033c74:	ldr	x8, [x20]
100033c78:	add	x9, x19, w24, sxtw #3
100033c7c:	lsl	x21, x9, #4
100033c80:	ldr	x0, [x8, x21]
100033c84:	bl	0x1002ba004 ; symbol stub for: _free
100033c88:	ldr	x8, [x20]
100033c8c:	add	x8, x8, x21
100033c90:	ldr	x0, [x8, #0x10]
100033c94:	bl	0x1002ba004 ; symbol stub for: _free
100033c98:	ldr	x8, [x20]
100033c9c:	add	x9, x8, x21
100033ca0:	str	xzr, [x9]
100033ca4:	str	xzr, [x9, #0x10]
100033ca8:	add	x19, x19, #0x1
100033cac:	ldrsw	x9, [x20, #0x10]
100033cb0:	add	x21, x21, #0x90
100033cb4:	cmp	x19, x9
100033cb8:	b.lt	0x100033c80
100033cbc:	str	w24, [x20, #0x10]
100033cc0:	ldp	q0, q1, [sp, #0xb0]
100033cc4:	stur	q0, [x29, #-0x90]
100033cc8:	ldr	x8, [sp, #0xc8]
100033ccc:	ldr	w21, [x28]
100033cd0:	ldr	x20, [x28, #0x10]
100033cd4:	adrp	x9, 2950 ; 0x100bb9000
100033cd8:	ldr	x0, [x9, #0xc70]
100033cdc:	str	q0, [sp, #0xd0]
100033ce0:	fmov	x19, d1
100033ce4:	str	q1, [sp, #0x70]
100033ce8:	str	d1, [sp, #0xe0]
100033cec:	str	x8, [sp, #0xe8]
100033cf0:	add	x1, sp, #0xd0
100033cf4:	bl	_env_carrier_owns
100033cf8:	eor	w8, w0, #0x1
100033cfc:	ldr	w9, [sp, #0x88]
100033d00:	and	w8, w9, w8
100033d04:	cmp	w8, #0x1
100033d08:	b.ne	0x100034dd0
100033d0c:	cmp	w21, #0x8
100033d10:	b.ne	0x100033d1c
100033d14:	cmp	x20, x19
100033d18:	b.eq	0x100034dd0
100033d1c:	adrp	x8, 2950 ; 0x100bb9000
100033d20:	add	x8, x8, #0xc50
100033d24:	ldr	x9, [x8]
100033d28:	ldr	x8, [x8, #0x10]
100033d2c:	cmp	x9, #0x0
100033d30:	csel	x0, x8, x9, eq
100033d34:	ldur	q1, [x29, #-0x90]
100033d38:	ldr	q0, [sp, #0x70]
100033d3c:	stp	q1, q0, [sp, #0xd0]
100033d40:	add	x1, sp, #0xd0
100033d44:	bl	_env_journal_discard_fresh
100033d48:	tbnz	w0, #0x0, 0x100034dd0
100033d4c:	ldr	x0, [x19]
100033d50:	bl	0x1002ba004 ; symbol stub for: _free
100033d54:	ldr	x0, [x19, #0x10]
100033d58:	b	0x100034848
100033d5c:	add	x8, sp, #0xd0
100033d60:	bl	_create_void
100033d64:	ldp	q0, q1, [sp, #0xd0]
100033d68:	stp	q0, q1, [x28]
100033d6c:	ldrb	w8, [x28, #0x4]
100033d70:	tbnz	w8, #0x0, 0x100034dd0
100033d74:	mov	w8, #0x1
100033d78:	strb	w8, [x28, #0x4]
100033d7c:	adrp	x8, 2950 ; 0x100bb9000
100033d80:	ldr	x8, [x8, #0xc78]
100033d84:	str	x8, [x28, #0x8]
100033d88:	b	0x100034dd0
100033d8c:	ldrb	w8, [x21, #0x28]
100033d90:	tbz	w8, #0x0, 0x10003431c
100033d94:	mov	x22, #0x0
100033d98:	b	0x10003432c
100033d9c:	ldur	x8, [x29, #-0x70]
100033da0:	adrp	x9, 840 ; 0x10037b000
100033da4:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100033da8:	ldr	x9, [x9]
100033dac:	cmp	x9, x8
100033db0:	b.ne	0x100036a68
100033db4:	mov	x0, x28
100033db8:	mov	x1, x21
100033dbc:	mov	x2, x20
100033dc0:	add	sp, sp, #0x200
100033dc4:	ldp	x29, x30, [sp, #0x60]
100033dc8:	ldp	x20, x19, [sp, #0x50]
100033dcc:	ldp	x22, x21, [sp, #0x40]
100033dd0:	ldp	x24, x23, [sp, #0x30]
100033dd4:	ldp	x26, x25, [sp, #0x20]
100033dd8:	ldp	x28, x27, [sp, #0x10]
100033ddc:	ldp	d9, d8, [sp], #0x70
100033de0:	b	_eval_call
100033de4:	ldr	x0, [x21, #0x50]
100033de8:	cbz	x0, 0x100033eb0
100033dec:	ldr	w8, [x0]
100033df0:	cmp	w8, #0x4
100033df4:	b.ne	0x100033eb0
100033df8:	ldr	x2, [x0, #0x50]
100033dfc:	mov	x1, x20
100033e00:	bl	_eval_binding
100033e04:	cbz	x0, 0x100033eb0
100033e08:	ldr	w8, [x0, #0x6c]
100033e0c:	cbnz	w8, 0x100033eb0
100033e10:	ldr	w8, [x0, #0x30]
100033e14:	cmp	w8, #0x6
100033e18:	b.ne	0x100033eb0
100033e1c:	ldr	x8, [x21, #0x50]
100033e20:	cbnz	x8, 0x1000344f8
100033e24:	b	0x100034858
100033e28:	ldr	w8, [x21, #0x5c]
100033e2c:	sub	w8, w8, #0x2
100033e30:	cmp	w8, #0xf
100033e34:	b.hi	0x1000343a0
100033e38:	adrp	x9, 787 ; 0x100346000
100033e3c:	add	x9, x9, #0xaec
100033e40:	ldr	w1, [x9, w8, uxtw #2]
100033e44:	b	0x1000343a4
100033e48:	adrp	x8, 840 ; 0x10037b000
100033e4c:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100033e50:	ldr	x0, [x8]
100033e54:	stp	x24, x26, [sp]
100033e58:	adrp	x1, 654 ; 0x1002c1000
100033e5c:	add	x1, x1, #0xa86 ; literal pool for: "Error: Unknown variant '%s' for union '%s'\n"
100033e60:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
100033e64:	b	0x100034878
100033e68:	ldur	x8, [x29, #-0x70]
100033e6c:	adrp	x9, 840 ; 0x10037b000
100033e70:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100033e74:	ldr	x9, [x9]
100033e78:	cmp	x9, x8
100033e7c:	b.ne	0x100036a68
100033e80:	mov	x0, x28
100033e84:	mov	x1, #0x0
100033e88:	mov	w2, #0x0
100033e8c:	add	sp, sp, #0x200
100033e90:	ldp	x29, x30, [sp, #0x60]
100033e94:	ldp	x20, x19, [sp, #0x50]
100033e98:	ldp	x22, x21, [sp, #0x40]
100033e9c:	ldp	x24, x23, [sp, #0x30]
100033ea0:	ldp	x26, x25, [sp, #0x20]
100033ea4:	ldp	x28, x27, [sp, #0x10]
100033ea8:	ldp	d9, d8, [sp], #0x70
100033eac:	b	_eval_create_tuple
100033eb0:	mov	x0, x20
100033eb4:	mov	x1, x21
100033eb8:	bl	_env_qualified_import_literal
100033ebc:	cbz	x0, 0x1000344d0
100033ec0:	ldur	x8, [x29, #-0x70]
100033ec4:	adrp	x9, 840 ; 0x10037b000
100033ec8:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100033ecc:	ldr	x9, [x9]
100033ed0:	cmp	x9, x8
100033ed4:	b.ne	0x100036a68
100033ed8:	mov	x1, x0
100033edc:	mov	x0, x28
100033ee0:	mov	x2, x20
100033ee4:	mov	x3, #0x0
100033ee8:	add	sp, sp, #0x200
100033eec:	ldp	x29, x30, [sp, #0x60]
100033ef0:	ldp	x20, x19, [sp, #0x50]
100033ef4:	ldp	x22, x21, [sp, #0x40]
100033ef8:	ldp	x24, x23, [sp, #0x30]
100033efc:	ldp	x26, x25, [sp, #0x20]
100033f00:	ldp	x28, x27, [sp, #0x10]
100033f04:	ldp	d9, d8, [sp], #0x70
100033f08:	b	_eval_expression_with_record_origin
100033f0c:	str	x28, [sp, #0x68]
100033f10:	mov	x0, x20
100033f14:	mov	x1, x25
100033f18:	bl	_env_get_struct
100033f1c:	cbz	x0, 0x100034644
100033f20:	mov	x28, x0
100033f24:	str	x25, [sp, #0x30]
100033f28:	lsl	x0, x24, #3
100033f2c:	bl	0x1002ba130 ; symbol stub for: _malloc
100033f30:	str	x0, [sp, #0x50]
100033f34:	lsl	x0, x24, #5
100033f38:	bl	0x1002ba130 ; symbol stub for: _malloc
100033f3c:	str	x0, [sp, #0x70]
100033f40:	str	x24, [sp, #0x48]
100033f44:	cmp	w24, #0x1
100033f48:	b.lt	0x100034474
100033f4c:	mov	x27, #0x0
100033f50:	b	0x10003417c
100033f54:	ldp	q0, q1, [x19]
100033f58:	stp	q0, q1, [x28]
100033f5c:	mov	x0, x23
100033f60:	mov	x1, x25
100033f64:	bl	_eval_discard_callable_values
100033f68:	b	0x100034b18
100033f6c:	ldr	w8, [sp, #0xd0]
100033f70:	cmp	w8, #0x6
100033f74:	ldr	x8, [sp, #0xe0]
100033f78:	ccmp	x8, #0x0, #0x4, eq
100033f7c:	cset	w9, eq
100033f80:	str	x8, [sp, #0x48]
100033f84:	b.ne	0x1000344b8
100033f88:	mov	w24, #0x0
100033f8c:	mov	x1, x25
100033f90:	b	0x1000348bc
100033f94:	adrp	x9, 840 ; 0x10037b000
100033f98:	ldr	x9, [x9, #0x680] ; literal pool symbol address: ___stderrp
100033f9c:	ldr	x0, [x9]
100033fa0:	str	x8, [sp]
100033fa4:	adrp	x1, 654 ; 0x1002c1000
100033fa8:	add	x1, x1, #0xbfc ; literal pool for: "Error: Tuple index access on non-tuple value (type %d)\n"
100033fac:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
100033fb0:	b	0x100034dc8
100033fb4:	adrp	x8, 840 ; 0x10037b000
100033fb8:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100033fbc:	ldr	x3, [x8]
100033fc0:	adrp	x0, 654 ; 0x1002c1000
100033fc4:	add	x0, x0, #0xd55 ; literal pool for: "I require exactly one operand for try propagation.\n"
100033fc8:	mov	w1, #0x33
100033fcc:	b	0x100034870
100033fd0:	and	w8, w22, #0xfffffffc
100033fd4:	cmp	w8, #0x40
100033fd8:	b.ne	0x100036394
100033fdc:	cmp	w23, #0x2
100033fe0:	b.ne	0x100034800
100033fe4:	ldr	x8, [x21, #0x58]
100033fe8:	ldr	x1, [x8]
100033fec:	add	x0, sp, #0xd0
100033ff0:	mov	x2, x20
100033ff4:	mov	x3, #0x0
100033ff8:	bl	_eval_expression_with_record_origin
100033ffc:	ldrb	w8, [sp, #0xd4]
100034000:	cmp	w8, #0x1
100034004:	b.eq	0x100033b44
100034008:	ldr	x8, [x21, #0x58]
10003400c:	ldr	x1, [x8, #0x8]
100034010:	add	x0, sp, #0xb0
100034014:	mov	x2, x20
100034018:	mov	x3, #0x0
10003401c:	bl	_eval_expression_with_record_origin
100034020:	ldrb	w8, [sp, #0xb4]
100034024:	cmp	w8, #0x1
100034028:	b.eq	0x1000347a4
10003402c:	ldr	w9, [sp, #0xd0]
100034030:	ldr	w8, [sp, #0xb0]
100034034:	orr	w10, w9, w8
100034038:	cbnz	w10, 0x100035670
10003403c:	ldr	x8, [sp, #0xe0]
100034040:	ldr	x9, [sp, #0xc0]
100034044:	cmp	x8, x9
100034048:	cset	w10, gt
10003404c:	cset	w11, ge
100034050:	cmp	w22, #0x42
100034054:	csel	w10, w10, w11, eq
100034058:	cmp	x8, x9
10003405c:	cset	w8, lt
100034060:	cset	w9, le
100034064:	cmp	w22, #0x40
100034068:	csel	w8, w8, w9, eq
10003406c:	cmp	w22, #0x41
100034070:	csel	w0, w10, w8, gt
100034074:	b	0x1000367b0
100034078:	mov	x13, #0x0
10003407c:	strb	wzr, [x0, x13]
100034080:	mov	x8, x28
100034084:	mov	x20, x0
100034088:	bl	_create_string
10003408c:	ldr	x8, [x28, #0x10]
100034090:	adrp	x9, 2949 ; 0x100bb9000
100034094:	add	x9, x9, #0xc68
100034098:	str	x8, [x9]
10003409c:	ldr	x0, [x9, #0x8]
1000340a0:	ldp	q0, q1, [x28]
1000340a4:	stp	q0, q1, [sp, #0xd0]
1000340a8:	add	x1, sp, #0xd0
1000340ac:	bl	_env_carrier_track_string
1000340b0:	mov	x0, x20
1000340b4:	bl	0x1002ba004 ; symbol stub for: _free
1000340b8:	b	0x100034dd0
1000340bc:	mov	x22, #0x0
1000340c0:	mov	x23, #0x0
1000340c4:	mov	x0, x28
1000340c8:	mov	x1, x26
1000340cc:	mov	x2, x27
1000340d0:	mov	x3, x24
1000340d4:	mov	x4, x23
1000340d8:	mov	x5, x22
1000340dc:	mov	x6, x25
1000340e0:	bl	_eval_create_union
1000340e4:	ldr	x0, [x21, #0x70]
1000340e8:	mov	x1, x22
1000340ec:	mov	x2, x25
1000340f0:	bl	_discard_record_literal_inputs
1000340f4:	mov	x0, x22
1000340f8:	mov	x1, x25
1000340fc:	bl	_eval_discard_callable_values
100034100:	cmp	w25, #0x1
100034104:	b.ge	0x100034150
100034108:	b	0x100034dd0
10003410c:	cbz	w9, 0x100034410
100034110:	cmp	w9, #0x1
100034114:	b.ne	0x100034414
100034118:	tst	x8, #0x7fffffffffffffff
10003411c:	b.ne	0x100034414
100034120:	ldr	x1, [x21, #0x60]
100034124:	b	0x100034418
100034128:	ldp	q0, q1, [x19]
10003412c:	ldr	x8, [sp, #0x68]
100034130:	stp	q0, q1, [x8]
100034134:	ldr	x0, [x21, #0x70]
100034138:	mov	x1, x22
10003413c:	mov	x2, x28
100034140:	bl	_discard_record_literal_inputs
100034144:	mov	x0, x22
100034148:	mov	x1, x28
10003414c:	bl	_eval_discard_callable_values
100034150:	mov	x0, x23
100034154:	bl	0x1002ba004 ; symbol stub for: _free
100034158:	mov	x0, x22
10003415c:	bl	0x1002ba004 ; symbol stub for: _free
100034160:	b	0x100034dd0
100034164:	ldrb	w8, [x19, #0x10]
100034168:	str	x8, [x19, #0x10]
10003416c:	add	x27, x27, #0x1
100034170:	ldr	x8, [sp, #0x88]
100034174:	cmp	x27, x8
100034178:	b.eq	0x100034474
10003417c:	ldp	x8, x9, [x21, #0x58]
100034180:	ldr	x23, [x8, x27, lsl #3]
100034184:	ldr	x8, [sp, #0x50]
100034188:	str	x23, [x8, x27, lsl #3]
10003418c:	ldr	x8, [sp, #0x70]
100034190:	add	x19, x8, x27, lsl #5
100034194:	ldr	x1, [x9, x27, lsl #3]
100034198:	add	x0, sp, #0xd0
10003419c:	mov	x2, x20
1000341a0:	mov	x3, #0x0
1000341a4:	bl	_eval_expression_with_record_origin
1000341a8:	ldp	q0, q1, [sp, #0xd0]
1000341ac:	stp	q0, q1, [x19]
1000341b0:	ldrb	w8, [x19, #0x4]
1000341b4:	cmp	w8, #0x1
1000341b8:	b.eq	0x10003481c
1000341bc:	ldr	w22, [x28, #0x38]
1000341c0:	cmp	w22, #0x1
1000341c4:	b.lt	0x10003416c
1000341c8:	mov	x26, #0x0
1000341cc:	ldr	x25, [x28, #0x10]
1000341d0:	ldrb	w24, [x23]
1000341d4:	b	0x1000341e4
1000341d8:	add	x26, x26, #0x1
1000341dc:	cmp	x22, x26
1000341e0:	b.eq	0x10003416c
1000341e4:	ldr	x0, [x25, x26, lsl #3]
1000341e8:	ldrb	w8, [x0]
1000341ec:	cmp	w8, w24
1000341f0:	b.ne	0x1000341d8
1000341f4:	mov	x1, x23
1000341f8:	bl	0x1002ba58c ; symbol stub for: _strcmp
1000341fc:	cbnz	w0, 0x1000341d8
100034200:	ldr	x8, [x28, #0x18]
100034204:	ldr	w8, [x8, x26, lsl #2]
100034208:	cmp	w8, #0x1
10003420c:	b.ne	0x10003416c
100034210:	ldr	w8, [x19]
100034214:	cbz	w8, 0x100034164
100034218:	adrp	x8, 839 ; 0x10037b000
10003421c:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100034220:	ldr	x3, [x8]
100034224:	adrp	x0, 656 ; 0x1002c4000
100034228:	add	x0, x0, #0x418 ; literal pool for: "I require a checked integer at a byte record field.\n"
10003422c:	mov	w1, #0x34
100034230:	mov	w2, #0x1
100034234:	bl	0x1002ba04c ; symbol stub for: _fwrite
100034238:	add	w1, w27, #0x1
10003423c:	ldr	x19, [sp, #0x70]
100034240:	mov	x0, x19
100034244:	bl	_eval_discard_callable_values
100034248:	ldr	x0, [x21, #0x60]
10003424c:	add	w2, w27, #0x1
100034250:	mov	x1, x19
100034254:	bl	_discard_record_literal_inputs
100034258:	ldr	x0, [sp, #0x50]
10003425c:	bl	0x1002ba004 ; symbol stub for: _free
100034260:	mov	x0, x19
100034264:	bl	0x1002ba004 ; symbol stub for: _free
100034268:	b	0x100034660
10003426c:	ldr	x9, [x22, #0x28]
100034270:	cbz	x9, 0x1000347d8
100034274:	mov	x26, #0x0
100034278:	ldr	w24, [x9, w8, uxtw #2]
10003427c:	ldr	w8, [x21, #0x68]
100034280:	cmp	w24, w8
100034284:	b.ne	0x1000342f8
100034288:	cbz	w24, 0x1000347b0
10003428c:	sxtw	x0, w24
100034290:	mov	w1, #0x20
100034294:	bl	0x1002b9dac ; symbol stub for: _calloc
100034298:	cbz	x0, 0x100034dc8
10003429c:	mov	x27, x0
1000342a0:	cmp	w24, #0x1
1000342a4:	b.lt	0x100034d60
1000342a8:	mov	x25, #0x0
1000342ac:	mov	w19, w24
1000342b0:	mov	x23, x27
1000342b4:	ldr	x8, [x21, #0x60]
1000342b8:	ldr	x1, [x8, x25, lsl #3]
1000342bc:	add	x0, sp, #0xd0
1000342c0:	mov	x2, x20
1000342c4:	mov	x3, #0x0
1000342c8:	bl	_eval_expression_with_record_origin
1000342cc:	ldp	q0, q1, [sp, #0xd0]
1000342d0:	stp	q0, q1, [x23]
1000342d4:	ldrb	w8, [x23, #0x4]
1000342d8:	cmp	w8, #0x1
1000342dc:	b.eq	0x100034e8c
1000342e0:	add	x25, x25, #0x1
1000342e4:	add	x23, x23, #0x20
1000342e8:	cmp	x19, x25
1000342ec:	b.ne	0x1000342b4
1000342f0:	mov	w19, #0x1
1000342f4:	b	0x100034d64
1000342f8:	adrp	x8, 839 ; 0x10037b000
1000342fc:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100034300:	ldr	x3, [x8]
100034304:	adrp	x0, 653 ; 0x1002c1000
100034308:	add	x0, x0, #0xcd6 ; literal pool for: "I require matching perform and handler argument counts.\n"
10003430c:	mov	w1, #0x38
100034310:	mov	w2, #0x1
100034314:	bl	0x1002ba04c ; symbol stub for: _fwrite
100034318:	b	0x100034dc8
10003431c:	ldr	x1, [x21, #0x50]
100034320:	mov	x0, x20
100034324:	bl	_env_get_var
100034328:	mov	x22, x0
10003432c:	ldr	x23, [x21, #0x50]
100034330:	adrp	x1, 646 ; 0x1002ba000
100034334:	add	x1, x1, #0xdbd ; literal pool for: "array_push"
100034338:	mov	x0, x23
10003433c:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034340:	cbz	w0, 0x100034360
100034344:	cbz	x22, 0x100034f1c
100034348:	ldp	q0, q1, [x22, #0x30]
10003434c:	stp	q0, q1, [sp, #0xd0]
100034350:	add	x1, sp, #0xd0
100034354:	mov	x0, x28
100034358:	bl	_eval_borrowed_value
10003435c:	b	0x100034dd0
100034360:	mov	x0, x20
100034364:	mov	x1, x23
100034368:	bl	_env_get_function
10003436c:	cbz	x0, 0x100034344
100034370:	ldrb	w8, [x0, #0x50]
100034374:	tbnz	w8, #0x0, 0x100034344
100034378:	ldr	x8, [x0, #0x38]
10003437c:	cbz	x8, 0x100034344
100034380:	ldr	x8, [x20, #0xf0]
100034384:	ldr	x1, [x0, #0x58]
100034388:	cbz	x8, 0x100034eac
10003438c:	cbz	x1, 0x100034344
100034390:	mov	x0, x8
100034394:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034398:	cbnz	w0, 0x100034344
10003439c:	b	0x100034eb0
1000343a0:	mov	w1, #0x0
1000343a4:	mov	x0, x28
1000343a8:	mov	w2, #0x0
1000343ac:	mov	w3, #0x0
1000343b0:	bl	_eval_create_array
1000343b4:	ldr	w8, [x21, #0x5c]
1000343b8:	cmp	w8, #0x1
1000343bc:	cset	w8, eq
1000343c0:	ldr	x9, [x28, #0x10]
1000343c4:	strb	w8, [x9, #0x18]
1000343c8:	b	0x100034dd0
1000343cc:	mov	x24, #0x0
1000343d0:	ldp	w5, w6, [x21, #0x4]
1000343d4:	mov	x0, x28
1000343d8:	mov	x1, x23
1000343dc:	mov	x2, x24
1000343e0:	mov	x3, x22
1000343e4:	mov	x4, x20
1000343e8:	bl	_call_function_at
1000343ec:	ldr	w8, [x28]
1000343f0:	cmp	w8, #0x3
1000343f4:	b.ne	0x100034404
1000343f8:	ldr	x8, [x28, #0x10]
1000343fc:	adrp	x9, 2949 ; 0x100bb9000
100034400:	str	x8, [x9, #0xc68]
100034404:	mov	x0, x24
100034408:	mov	x1, x22
10003440c:	b	0x100034438
100034410:	cbz	x8, 0x100034120
100034414:	ldr	x1, [x21, #0x58]
100034418:	mov	x0, x28
10003441c:	mov	x2, x20
100034420:	bl	_eval_statement
100034424:	b	0x100034dd0
100034428:	ldp	q0, q1, [x19]
10003442c:	stp	q0, q1, [x28]
100034430:	mov	x0, x24
100034434:	mov	x1, x25
100034438:	bl	_eval_discard_callable_values
10003443c:	mov	x0, x24
100034440:	b	0x100034b14
100034444:	ldp	q0, q1, [x28]
100034448:	stp	q0, q1, [sp, #0xd0]
10003444c:	add	x1, sp, #0xd0
100034450:	mov	x0, x20
100034454:	mov	x2, x25
100034458:	bl	_env_carrier_edges
10003445c:	mov	x0, x25
100034460:	bl	0x1002ba004 ; symbol stub for: _free
100034464:	mov	x0, x23
100034468:	mov	x1, x22
10003446c:	bl	_eval_discard_callable_values
100034470:	b	0x100034b18
100034474:	ldp	x0, x20, [sp, #0x68]
100034478:	ldr	x1, [sp, #0x30]
10003447c:	ldp	x19, x22, [sp, #0x48]
100034480:	mov	x2, x22
100034484:	mov	x3, x20
100034488:	mov	x4, x19
10003448c:	bl	_eval_create_struct
100034490:	mov	x0, x20
100034494:	ldr	x1, [sp, #0x88]
100034498:	bl	_eval_discard_callable_values
10003449c:	ldr	x0, [x21, #0x60]
1000344a0:	mov	x1, x20
1000344a4:	mov	x2, x19
1000344a8:	bl	_discard_record_literal_inputs
1000344ac:	mov	x0, x22
1000344b0:	bl	0x1002ba004 ; symbol stub for: _free
1000344b4:	b	0x1000340b0
1000344b8:	ldr	w24, [x8, #0x18]
1000344bc:	cbz	x25, 0x1000348b8
1000344c0:	mov	w8, #0x1
1000344c4:	str	w8, [sp, #0x2c]
1000344c8:	mov	x1, x25
1000344cc:	b	0x1000348c4
1000344d0:	ldr	x8, [x21, #0x50]
1000344d4:	cbz	x8, 0x100034858
1000344d8:	ldr	w9, [x8]
1000344dc:	cmp	w9, #0x4
1000344e0:	b.ne	0x1000344f8
1000344e4:	ldr	x1, [x8, #0x50]
1000344e8:	ldp	w2, w3, [x8, #0x4]
1000344ec:	mov	x0, x20
1000344f0:	bl	_env_get_var_visible_at
1000344f4:	cbz	x0, 0x1000352cc
1000344f8:	ldr	x1, [x21, #0x50]
1000344fc:	add	x0, sp, #0xd0
100034500:	mov	x2, x20
100034504:	mov	x3, #0x0
100034508:	bl	_eval_expression_with_record_origin
10003450c:	ldrb	w8, [sp, #0xd4]
100034510:	cmp	w8, #0x1
100034514:	b.eq	0x100033b44
100034518:	ldr	w8, [sp, #0xd0]
10003451c:	cmp	w8, #0x6
100034520:	b.ne	0x1000352b0
100034524:	ldr	x2, [x21, #0x58]
100034528:	ldr	x1, [sp, #0xe0]
10003452c:	add	x0, sp, #0xb0
100034530:	bl	_eval_record_field_value
100034534:	ldr	w8, [sp, #0xb0]
100034538:	cmp	w8, #0x3
10003453c:	b.ne	0x1000355d0
100034540:	ldr	x8, [sp, #0xc0]
100034544:	adrp	x9, 2949 ; 0x100bb9000
100034548:	str	x8, [x9, #0xc68]
10003454c:	ldp	q0, q1, [sp, #0xb0]
100034550:	stp	q0, q1, [x29, #-0x90]
100034554:	sub	x1, x29, #0x90
100034558:	mov	x0, x20
10003455c:	bl	_env_carrier_track_string
100034560:	b	0x1000347a4
100034564:	adrp	x10, 839 ; 0x10037b000
100034568:	ldr	x10, [x10, #0x680] ; literal pool symbol address: ___stderrp
10003456c:	ldr	x0, [x10]
100034570:	stp	x8, x9, [sp]
100034574:	adrp	x1, 653 ; 0x1002c1000
100034578:	add	x1, x1, #0xc34 ; literal pool for: "Error: Tuple index %d out of bounds (tuple has %d elements)\n"
10003457c:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
100034580:	b	0x100034dc8
100034584:	cmp	w23, #0x2
100034588:	b.ne	0x1000347e4
10003458c:	ldr	x8, [x21, #0x58]
100034590:	ldr	x1, [x8]
100034594:	add	x0, sp, #0xd0
100034598:	mov	x2, x20
10003459c:	mov	x3, #0x0
1000345a0:	bl	_eval_expression_with_record_origin
1000345a4:	ldrb	w8, [sp, #0xd4]
1000345a8:	cmp	w8, #0x1
1000345ac:	b.eq	0x100033b44
1000345b0:	ldr	x8, [x21, #0x58]
1000345b4:	ldr	x1, [x8, #0x8]
1000345b8:	add	x0, sp, #0xb0
1000345bc:	mov	x2, x20
1000345c0:	mov	x3, #0x0
1000345c4:	bl	_eval_expression_with_record_origin
1000345c8:	ldrb	w8, [sp, #0xb4]
1000345cc:	cmp	w8, #0x1
1000345d0:	b.eq	0x1000347a4
1000345d4:	ldr	w8, [sp, #0xd0]
1000345d8:	cmp	w8, #0x5
1000345dc:	ldr	w9, [sp, #0xb0]
1000345e0:	ccmp	w9, #0x5, #0x4, ne
1000345e4:	cset	w10, eq
1000345e8:	cmp	w8, #0x4
1000345ec:	b.eq	0x1000355e0
1000345f0:	tbnz	w10, #0x0, 0x1000355e0
1000345f4:	cmp	w9, #0x4
1000345f8:	b.eq	0x1000355e0
1000345fc:	orr	w10, w8, w9
100034600:	cbnz	w10, 0x1000357b0
100034604:	cmp	w22, #0x3a
100034608:	b.le	0x100035a64
10003460c:	cmp	w22, #0x3b
100034610:	b.eq	0x100035d18
100034614:	cmp	w22, #0x3c
100034618:	b.ne	0x100035d28
10003461c:	ldr	x8, [sp, #0xc0]
100034620:	cbz	x8, 0x100035d48
100034624:	ldr	x9, [sp, #0xe0]
100034628:	cmn	x8, #0x1
10003462c:	b.ne	0x10003463c
100034630:	mov	x0, #-0x8000000000000000
100034634:	cmp	x9, x0
100034638:	b.eq	0x1000353d0
10003463c:	sdiv	x0, x9, x8
100034640:	b	0x1000353d0
100034644:	adrp	x8, 839 ; 0x10037b000
100034648:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
10003464c:	ldr	x0, [x8]
100034650:	str	x25, [sp]
100034654:	adrp	x1, 653 ; 0x1002c1000
100034658:	add	x1, x1, #0x9ab ; literal pool for: "Error: Undefined struct '%s'\n"
10003465c:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
100034660:	ldr	x8, [sp, #0x68]
100034664:	b	0x100034dcc
100034668:	ldr	w8, [x20, #0x10]
10003466c:	cmp	w24, w8
100034670:	b.ge	0x1000346c0
100034674:	sxtw	x19, w24
100034678:	ldr	x8, [x20]
10003467c:	add	x9, x19, w24, sxtw #3
100034680:	lsl	x21, x9, #4
100034684:	ldr	x0, [x8, x21]
100034688:	bl	0x1002ba004 ; symbol stub for: _free
10003468c:	ldr	x8, [x20]
100034690:	add	x8, x8, x21
100034694:	ldr	x0, [x8, #0x10]
100034698:	bl	0x1002ba004 ; symbol stub for: _free
10003469c:	ldr	x8, [x20]
1000346a0:	add	x9, x8, x21
1000346a4:	str	xzr, [x9]
1000346a8:	str	xzr, [x9, #0x10]
1000346ac:	add	x19, x19, #0x1
1000346b0:	ldrsw	x9, [x20, #0x10]
1000346b4:	add	x21, x21, #0x90
1000346b8:	cmp	x19, x9
1000346bc:	b.lt	0x100034684
1000346c0:	str	w24, [x20, #0x10]
1000346c4:	ldp	q0, q1, [sp, #0xb0]
1000346c8:	str	q0, [sp, #0x90]
1000346cc:	ldr	x8, [sp, #0xc8]
1000346d0:	ldur	w21, [x29, #-0x90]
1000346d4:	ldur	x19, [x29, #-0x80]
1000346d8:	adrp	x9, 2949 ; 0x100bb9000
1000346dc:	ldr	x0, [x9, #0xc70]
1000346e0:	str	q0, [sp, #0xd0]
1000346e4:	fmov	x20, d1
1000346e8:	str	q1, [sp, #0x70]
1000346ec:	str	d1, [sp, #0xe0]
1000346f0:	str	x8, [sp, #0xe8]
1000346f4:	add	x1, sp, #0xd0
1000346f8:	bl	_env_carrier_owns
1000346fc:	eor	w8, w0, #0x1
100034700:	ldr	w9, [sp, #0x88]
100034704:	and	w8, w9, w8
100034708:	cmp	w8, #0x1
10003470c:	b.ne	0x100034768
100034710:	cmp	w21, #0x8
100034714:	b.ne	0x100034720
100034718:	cmp	x19, x20
10003471c:	b.eq	0x100034768
100034720:	adrp	x8, 2949 ; 0x100bb9000
100034724:	add	x8, x8, #0xc50
100034728:	ldr	x9, [x8]
10003472c:	ldr	x8, [x8, #0x10]
100034730:	cmp	x9, #0x0
100034734:	csel	x0, x8, x9, eq
100034738:	ldr	q1, [sp, #0x90]
10003473c:	ldr	q0, [sp, #0x70]
100034740:	stp	q1, q0, [sp, #0xd0]
100034744:	add	x1, sp, #0xd0
100034748:	bl	_env_journal_discard_fresh
10003474c:	tbnz	w0, #0x0, 0x100034768
100034750:	ldr	x0, [x20]
100034754:	bl	0x1002ba004 ; symbol stub for: _free
100034758:	ldr	x0, [x20, #0x10]
10003475c:	bl	0x1002ba004 ; symbol stub for: _free
100034760:	mov	x0, x20
100034764:	bl	0x1002ba004 ; symbol stub for: _free
100034768:	ldp	q0, q1, [x29, #-0x90]
10003476c:	b	0x1000347a8
100034770:	mov	x19, x28
100034774:	ldr	w8, [x28]
100034778:	cbnz	w23, 0x100034b24
10003477c:	cmp	w8, #0xe
100034780:	b.ne	0x100034b24
100034784:	mov	w23, #0xe
100034788:	str	w23, [x0]
10003478c:	ldr	x0, [sp, #0xc0]
100034790:	ldr	x8, [x19, #0x10]
100034794:	ldr	x9, [x0, #0x10]
100034798:	str	x8, [x9]
10003479c:	cmp	w22, #0x1
1000347a0:	b.ne	0x100034b50
1000347a4:	ldp	q0, q1, [sp, #0xb0]
1000347a8:	stp	q0, q1, [x28]
1000347ac:	b	0x100034dd0
1000347b0:	mov	w19, #0x0
1000347b4:	mov	x27, #0x0
1000347b8:	b	0x100034d64
1000347bc:	adrp	x8, 839 ; 0x10037b000
1000347c0:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
1000347c4:	ldr	x3, [x8]
1000347c8:	adrp	x0, 653 ; 0x1002c1000
1000347cc:	add	x0, x0, #0x8bd ; literal pool for: "I could not retain the global function name\n"
1000347d0:	mov	w1, #0x2c
1000347d4:	b	0x100034870
1000347d8:	mov	x26, #0x0
1000347dc:	mov	w24, #0x0
1000347e0:	b	0x10003427c
1000347e4:	adrp	x8, 839 ; 0x10037b000
1000347e8:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
1000347ec:	ldr	x3, [x8]
1000347f0:	adrp	x0, 653 ; 0x1002c1000
1000347f4:	add	x0, x0, #0xe00 ; literal pool for: "Error: Binary arithmetic operators require 2 arguments\n"
1000347f8:	mov	w1, #0x37
1000347fc:	b	0x100034870
100034800:	adrp	x8, 839 ; 0x10037b000
100034804:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100034808:	ldr	x3, [x8]
10003480c:	adrp	x0, 653 ; 0x1002c1000
100034810:	add	x0, x0, #0xfd3 ; literal pool for: "Error: Comparison operators require 2 arguments\n"
100034814:	mov	w1, #0x30
100034818:	b	0x100034870
10003481c:	ldp	q0, q1, [x19]
100034820:	ldp	x8, x19, [sp, #0x68]
100034824:	stp	q0, q1, [x8]
100034828:	mov	x0, x19
10003482c:	mov	x1, x27
100034830:	bl	_eval_discard_callable_values
100034834:	ldr	x0, [x21, #0x60]
100034838:	mov	x1, x19
10003483c:	mov	x2, x27
100034840:	bl	_discard_record_literal_inputs
100034844:	ldr	x0, [sp, #0x50]
100034848:	bl	0x1002ba004 ; symbol stub for: _free
10003484c:	mov	x0, x19
100034850:	bl	0x1002ba004 ; symbol stub for: _free
100034854:	b	0x100034dd0
100034858:	adrp	x8, 839 ; 0x10037b000
10003485c:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100034860:	ldr	x3, [x8]
100034864:	adrp	x0, 653 ; 0x1002c1000
100034868:	add	x0, x0, #0x9c9 ; literal pool for: "Error: NULL object in field access\n"
10003486c:	mov	w1, #0x23
100034870:	mov	w2, #0x1
100034874:	bl	0x1002ba04c ; symbol stub for: _fwrite
100034878:	ldur	x8, [x29, #-0x70]
10003487c:	adrp	x9, 839 ; 0x10037b000
100034880:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100034884:	ldr	x9, [x9]
100034888:	cmp	x9, x8
10003488c:	b.ne	0x100036a68
100034890:	mov	x8, x28
100034894:	add	sp, sp, #0x200
100034898:	ldp	x29, x30, [sp, #0x60]
10003489c:	ldp	x20, x19, [sp, #0x50]
1000348a0:	ldp	x22, x21, [sp, #0x40]
1000348a4:	ldp	x24, x23, [sp, #0x30]
1000348a8:	ldp	x26, x25, [sp, #0x20]
1000348ac:	ldp	x28, x27, [sp, #0x10]
1000348b0:	ldp	d9, d8, [sp], #0x70
1000348b4:	b	_create_void
1000348b8:	ldr	x1, [x8]
1000348bc:	str	w9, [sp, #0x2c]
1000348c0:	cbz	x1, 0x1000348d4
1000348c4:	mov	x0, x20
1000348c8:	bl	_env_get_struct
1000348cc:	str	x0, [sp, #0x50]
1000348d0:	b	0x1000348d8
1000348d4:	str	xzr, [sp, #0x50]
1000348d8:	str	x25, [sp, #0x30]
1000348dc:	str	x28, [sp, #0x68]
1000348e0:	ldr	w8, [x21, #0x68]
1000348e4:	str	x8, [sp, #0x88]
1000348e8:	add	w8, w24, w8
1000348ec:	add	w19, w8, #0x1
1000348f0:	sbfiz	x0, x19, #3, #32
1000348f4:	bl	0x1002ba130 ; symbol stub for: _malloc
1000348f8:	mov	x25, x0
1000348fc:	sbfiz	x0, x19, #5, #32
100034900:	bl	0x1002ba130 ; symbol stub for: _malloc
100034904:	mov	x23, x0
100034908:	cmp	w24, #0x1
10003490c:	b.lt	0x100034994
100034910:	mov	x27, #0x0
100034914:	str	xzr, [sp, #0x70]
100034918:	mov	w24, w24
10003491c:	ldr	x8, [sp, #0x48]
100034920:	ldr	x28, [x8, #0x8]
100034924:	b	0x100034960
100034928:	ldr	x10, [sp, #0x70]
10003492c:	sxtw	x8, w10
100034930:	str	x26, [x25, w10, sxtw #3]
100034934:	ldr	x9, [sp, #0x48]
100034938:	ldr	x9, [x9, #0x10]
10003493c:	add	x9, x9, x27, lsl #5
100034940:	ldp	q0, q1, [x9]
100034944:	add	x8, x23, x8, lsl #5
100034948:	stp	q0, q1, [x8]
10003494c:	add	w10, w10, #0x1
100034950:	str	x10, [sp, #0x70]
100034954:	add	x27, x27, #0x1
100034958:	cmp	x27, x24
10003495c:	b.eq	0x100034998
100034960:	ldr	x26, [x28, x27, lsl #3]
100034964:	ldr	x8, [sp, #0x88]
100034968:	cmp	w8, #0x1
10003496c:	b.lt	0x100034928
100034970:	ldr	x19, [x21, #0x58]
100034974:	ldr	x22, [sp, #0x88]
100034978:	ldr	x1, [x19], #0x8
10003497c:	mov	x0, x26
100034980:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034984:	cbz	w0, 0x100034954
100034988:	subs	x22, x22, #0x1
10003498c:	b.ne	0x100034978
100034990:	b	0x100034928
100034994:	str	xzr, [sp, #0x70]
100034998:	ldr	x22, [sp, #0x70]
10003499c:	mov	x26, x22
1000349a0:	ldr	x8, [sp, #0x88]
1000349a4:	cmp	w8, #0x1
1000349a8:	b.lt	0x100034ab0
1000349ac:	mov	x28, #0x0
1000349b0:	sxtw	x26, w22
1000349b4:	str	x26, [sp, #0x20]
1000349b8:	stp	x25, x23, [sp, #0x38]
1000349bc:	b	0x1000349d8
1000349c0:	add	x26, x26, #0x1
1000349c4:	add	x28, x28, #0x1
1000349c8:	ldr	x8, [sp, #0x88]
1000349cc:	cmp	x28, x8
1000349d0:	ldp	x25, x23, [sp, #0x38]
1000349d4:	b.eq	0x100034aac
1000349d8:	ldp	x8, x9, [x21, #0x58]
1000349dc:	ldr	x27, [x8, x28, lsl #3]
1000349e0:	str	x27, [x25, x26, lsl #3]
1000349e4:	add	x24, x23, x26, lsl #5
1000349e8:	ldr	x1, [x9, x28, lsl #3]
1000349ec:	add	x0, sp, #0xb0
1000349f0:	mov	x2, x20
1000349f4:	mov	x3, #0x0
1000349f8:	bl	_eval_expression_with_record_origin
1000349fc:	ldp	q0, q1, [sp, #0xb0]
100034a00:	stp	q0, q1, [x24]
100034a04:	ldrb	w8, [x24, #0x4]
100034a08:	cmp	w8, #0x1
100034a0c:	b.eq	0x100034a8c
100034a10:	ldr	x8, [sp, #0x50]
100034a14:	cbz	x8, 0x1000349c0
100034a18:	ldr	x8, [sp, #0x50]
100034a1c:	ldr	w23, [x8, #0x38]
100034a20:	cmp	w23, #0x1
100034a24:	b.lt	0x1000349c0
100034a28:	mov	x25, #0x0
100034a2c:	ldr	x8, [sp, #0x50]
100034a30:	ldr	x19, [x8, #0x10]
100034a34:	ldrb	w22, [x27]
100034a38:	b	0x100034a48
100034a3c:	add	x25, x25, #0x1
100034a40:	cmp	x23, x25
100034a44:	b.eq	0x1000349c0
100034a48:	ldr	x0, [x19, x25, lsl #3]
100034a4c:	ldrb	w8, [x0]
100034a50:	cmp	w8, w22
100034a54:	b.ne	0x100034a3c
100034a58:	mov	x1, x27
100034a5c:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034a60:	cbnz	w0, 0x100034a3c
100034a64:	ldr	x8, [sp, #0x50]
100034a68:	ldr	x8, [x8, #0x18]
100034a6c:	ldr	w8, [x8, x25, lsl #2]
100034a70:	cmp	w8, #0x1
100034a74:	b.ne	0x1000349c0
100034a78:	ldr	w8, [x24]
100034a7c:	cbnz	w8, 0x1000356c8
100034a80:	ldrb	w8, [x24, #0x10]
100034a84:	str	x8, [x24, #0x10]
100034a88:	b	0x1000349c0
100034a8c:	ldp	q0, q1, [x24]
100034a90:	ldr	x8, [sp, #0x68]
100034a94:	stp	q0, q1, [x8]
100034a98:	ldr	x8, [sp, #0x20]
100034a9c:	add	x19, x23, x8, lsl #5
100034aa0:	ldr	x8, [sp, #0x70]
100034aa4:	sub	w20, w26, w8
100034aa8:	b	0x100034af4
100034aac:	ldr	x22, [sp, #0x70]
100034ab0:	ldr	x9, [sp, #0x30]
100034ab4:	ldr	w8, [sp, #0x2c]
100034ab8:	tbnz	w8, #0x0, 0x100034ac4
100034abc:	ldr	x8, [sp, #0x48]
100034ac0:	ldr	x9, [x8]
100034ac4:	adrp	x8, 653 ; 0x1002c1000
100034ac8:	add	x8, x8, #0x9a1 ; literal pool for: "anonymous"
100034acc:	cmp	x9, #0x0
100034ad0:	csel	x1, x8, x9, eq
100034ad4:	ldr	x0, [sp, #0x68]
100034ad8:	mov	x2, x25
100034adc:	mov	x3, x23
100034ae0:	mov	x4, x26
100034ae4:	bl	_eval_create_struct
100034ae8:	sxtw	x8, w22
100034aec:	add	x19, x23, x8, lsl #5
100034af0:	sub	w20, w26, w22
100034af4:	mov	x0, x19
100034af8:	mov	x1, x20
100034afc:	bl	_eval_discard_callable_values
100034b00:	ldr	x0, [x21, #0x60]
100034b04:	mov	x1, x19
100034b08:	mov	x2, x20
100034b0c:	bl	_discard_record_literal_inputs
100034b10:	mov	x0, x25
100034b14:	bl	0x1002ba004 ; symbol stub for: _free
100034b18:	mov	x0, x23
100034b1c:	bl	0x1002ba004 ; symbol stub for: _free
100034b20:	b	0x100034dd0
100034b24:	cmp	w23, #0x3
100034b28:	b.le	0x10003528c
100034b2c:	cmp	w23, #0x8
100034b30:	b.le	0x100035584
100034b34:	cmp	w23, #0x9
100034b38:	b.eq	0x10003573c
100034b3c:	cmp	w23, #0xd
100034b40:	b.eq	0x100034790
100034b44:	cmp	w23, #0xe
100034b48:	b.eq	0x100034790
100034b4c:	b	0x10003576c
100034b50:	mov	w24, #0x1
100034b54:	mov	w26, #0x8
100034b58:	mov	w27, #0x20
100034b5c:	adrp	x25, 653 ; 0x1002c1000
100034b60:	add	x25, x25, #0x91d ; literal pool for: "Error: Unsupported array element type\n"
100034b64:	b	0x100034b98
100034b68:	ldr	x8, [sp, #0xc0]
100034b6c:	mov	w23, #0xe
100034b70:	str	w23, [x8]
100034b74:	ldr	x8, [x28, #0x10]
100034b78:	ldr	x9, [sp, #0xc0]
100034b7c:	ldr	x9, [x9, #0x10]
100034b80:	str	x8, [x9, x24, lsl #3]
100034b84:	add	x24, x24, #0x1
100034b88:	add	x26, x26, #0x8
100034b8c:	add	x27, x27, #0x20
100034b90:	cmp	x22, x24
100034b94:	b.eq	0x1000347a4
100034b98:	ldr	x8, [x21, #0x50]
100034b9c:	ldr	x1, [x8, x24, lsl #3]
100034ba0:	mov	x19, x28
100034ba4:	mov	x0, x28
100034ba8:	mov	x2, x20
100034bac:	mov	x3, #0x0
100034bb0:	bl	_eval_expression_with_record_origin
100034bb4:	ldrb	w8, [x28, #0x4]
100034bb8:	cmp	w8, #0x1
100034bbc:	b.eq	0x10003527c
100034bc0:	ldr	w8, [x19]
100034bc4:	cbnz	w23, 0x100034bd0
100034bc8:	cmp	w8, #0xe
100034bcc:	b.eq	0x100034b68
100034bd0:	cmp	w23, #0x3
100034bd4:	b.le	0x100034bfc
100034bd8:	cmp	w23, #0x8
100034bdc:	b.le	0x100034c4c
100034be0:	cmp	w23, #0x9
100034be4:	b.eq	0x100034cb0
100034be8:	cmp	w23, #0xe
100034bec:	b.eq	0x100034b74
100034bf0:	cmp	w23, #0xd
100034bf4:	b.eq	0x100034b74
100034bf8:	b	0x100034cf0
100034bfc:	cmp	w23, #0x1
100034c00:	b.gt	0x100034c24
100034c04:	cbz	w23, 0x100034b74
100034c08:	cmp	w23, #0x1
100034c0c:	b.ne	0x100034cf0
100034c10:	ldr	d0, [x28, #0x10]
100034c14:	ldr	x8, [sp, #0xc0]
100034c18:	ldr	x8, [x8, #0x10]
100034c1c:	str	d0, [x8, x24, lsl #3]
100034c20:	b	0x100034b84
100034c24:	cmp	w23, #0x2
100034c28:	b.eq	0x100034c9c
100034c2c:	cmp	w23, #0x3
100034c30:	b.ne	0x100034cf0
100034c34:	ldr	x0, [x28, #0x10]
100034c38:	bl	0x1002ba5b0 ; symbol stub for: _strdup
100034c3c:	ldr	x8, [sp, #0xc0]
100034c40:	ldr	x8, [x8, #0x10]
100034c44:	str	x0, [x8, x24, lsl #3]
100034c48:	b	0x100034b84
100034c4c:	cmp	w23, #0x4
100034c50:	b.eq	0x100034cc8
100034c54:	cmp	w23, #0x6
100034c58:	b.ne	0x100034cf0
100034c5c:	ldr	x8, [x28, #0x10]
100034c60:	ldp	x1, x2, [x8]
100034c64:	ldr	x3, [x8, #0x10]
100034c68:	ldr	w4, [x8, #0x18]
100034c6c:	sub	x0, x29, #0x90
100034c70:	bl	_eval_create_struct
100034c74:	ldur	x8, [x29, #-0x80]
100034c78:	ldr	x9, [sp, #0xc0]
100034c7c:	ldr	x9, [x9, #0x10]
100034c80:	str	x8, [x9, x24, lsl #3]
100034c84:	ldr	x8, [x21, #0x50]
100034c88:	add	x0, x8, x26
100034c8c:	mov	x1, x28
100034c90:	mov	w2, #0x1
100034c94:	bl	_discard_record_literal_inputs
100034c98:	b	0x100034b84
100034c9c:	ldrb	w8, [x28, #0x10]
100034ca0:	ldr	x9, [sp, #0xc0]
100034ca4:	ldr	x9, [x9, #0x10]
100034ca8:	strb	w8, [x9, x24]
100034cac:	b	0x100034b84
100034cb0:	ldr	x8, [sp, #0xc0]
100034cb4:	ldr	x8, [x8, #0x10]
100034cb8:	add	x8, x8, x27
100034cbc:	ldp	q0, q1, [x28]
100034cc0:	stp	q0, q1, [x8]
100034cc4:	b	0x100034b84
100034cc8:	sub	w8, w8, #0x6
100034ccc:	cmn	w8, #0x3
100034cd0:	b.ls	0x100036b00
100034cd4:	ldr	x8, [sp, #0xc0]
100034cd8:	ldr	x8, [x8, #0x10]
100034cdc:	add	x8, x8, x27
100034ce0:	ldp	q0, q1, [x28]
100034ce4:	stp	q0, q1, [x8]
100034ce8:	mov	w23, #0x4
100034cec:	b	0x100034b84
100034cf0:	adrp	x8, 839 ; 0x10037b000
100034cf4:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100034cf8:	ldr	x3, [x8]
100034cfc:	mov	x0, x25
100034d00:	mov	w1, #0x26
100034d04:	mov	w2, #0x1
100034d08:	bl	0x1002ba04c ; symbol stub for: _fwrite
100034d0c:	b	0x100034b84
100034d10:	adrp	x8, 839 ; 0x10037b000
100034d14:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100034d18:	ldr	x0, [x8]
100034d1c:	stp	x22, x19, [sp]
100034d20:	adrp	x1, 653 ; 0x1002c1000
100034d24:	add	x1, x1, #0x944 ; literal pool for: "Error: Unknown variant '%s' in union '%s'\n"
100034d28:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
100034d2c:	b	0x100034dc8
100034d30:	mov	w24, #0x0
100034d34:	b	0x10003427c
100034d38:	adrp	x9, 839 ; 0x10037b000
100034d3c:	ldr	x9, [x9, #0x680] ; literal pool symbol address: ___stderrp
100034d40:	ldr	x0, [x9]
100034d44:	stp	x8, x24, [sp, #0x10]
100034d48:	add	x8, sp, #0xd0
100034d4c:	stp	x8, x22, [sp]
100034d50:	adrp	x1, 653 ; 0x1002c1000
100034d54:	add	x1, x1, #0x96f ; literal pool for: "Error: Variant '%s.%s' expects %d fields, got %d\n"
100034d58:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
100034d5c:	b	0x100034dc8
100034d60:	mov	w19, #0x0
100034d64:	ldr	x21, [x22, #0x40]
100034d68:	adrp	x8, 2949 ; 0x100bb9000
100034d6c:	add	x8, x8, #0xc50
100034d70:	ldr	x23, [x8]
100034d74:	ldp	x8, x25, [x8, #0x8]
100034d78:	str	x8, [sp, #0x88]
100034d7c:	cmp	x21, x20
100034d80:	b.eq	0x100035104
100034d84:	mov	x0, x20
100034d88:	bl	_env_carrier_enabled
100034d8c:	tbnz	w0, #0x0, 0x100034d9c
100034d90:	mov	x0, x21
100034d94:	bl	_env_carrier_enabled
100034d98:	tbz	w0, #0x0, 0x10003509c
100034d9c:	mov	x0, x27
100034da0:	mov	x1, x24
100034da4:	bl	_eval_discard_callable_values
100034da8:	mov	x0, x27
100034dac:	bl	0x1002ba004 ; symbol stub for: _free
100034db0:	adrp	x8, 839 ; 0x10037b000
100034db4:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100034db8:	ldr	x1, [x8]
100034dbc:	adrp	x0, 653 ; 0x1002c1000
100034dc0:	add	x0, x0, #0xd0f ; literal pool for: "I do not support foreign handler environments with private carriers.\n"
100034dc4:	bl	0x1002b9fec ; symbol stub for: _fputs
100034dc8:	mov	x8, x28
100034dcc:	bl	_create_void
100034dd0:	ldur	x8, [x29, #-0x70]
100034dd4:	adrp	x9, 839 ; 0x10037b000
100034dd8:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100034ddc:	ldr	x9, [x9]
100034de0:	cmp	x9, x8
100034de4:	b.ne	0x100036a68
100034de8:	add	sp, sp, #0x200
100034dec:	ldp	x29, x30, [sp, #0x60]
100034df0:	ldp	x20, x19, [sp, #0x50]
100034df4:	ldp	x22, x21, [sp, #0x40]
100034df8:	ldp	x24, x23, [sp, #0x30]
100034dfc:	ldp	x26, x25, [sp, #0x20]
100034e00:	ldp	x28, x27, [sp, #0x10]
100034e04:	ldp	d9, d8, [sp], #0x70
100034e08:	ret
100034e0c:	cmp	w8, #0x4
100034e10:	b.eq	0x1000353dc
100034e14:	cmp	w8, #0x5
100034e18:	b.ne	0x1000353ac
100034e1c:	ldr	x20, [sp, #0xe0]
100034e20:	cbz	x20, 0x100036a88
100034e24:	mov	x0, x20
100034e28:	bl	_dyn_array_get_elem_type
100034e2c:	mov	x22, x0
100034e30:	mov	x0, x20
100034e34:	bl	_dyn_array_length
100034e38:	mov	x21, x0
100034e3c:	cmp	w22, #0x2
100034e40:	b.eq	0x1000357f0
100034e44:	cmp	w22, #0x1
100034e48:	b.ne	0x1000356ac
100034e4c:	mov	w0, #0x1
100034e50:	bl	_dyn_array_new
100034e54:	mov	x22, x0
100034e58:	cmp	x21, #0x1
100034e5c:	b.lt	0x10003582c
100034e60:	mov	x23, #0x0
100034e64:	mov	x0, x20
100034e68:	mov	x1, x23
100034e6c:	bl	_dyn_array_get_int
100034e70:	neg	x1, x0
100034e74:	mov	x0, x22
100034e78:	bl	_dyn_array_push_int
100034e7c:	add	x23, x23, #0x1
100034e80:	cmp	x21, x23
100034e84:	b.ne	0x100034e64
100034e88:	b	0x10003582c
100034e8c:	ldp	q0, q1, [x23]
100034e90:	stp	q0, q1, [x28]
100034e94:	mov	x0, x27
100034e98:	mov	x1, x25
100034e9c:	bl	_eval_discard_callable_values
100034ea0:	mov	x0, x27
100034ea4:	bl	0x1002ba004 ; symbol stub for: _free
100034ea8:	b	0x100034dd0
100034eac:	cbnz	x1, 0x100034344
100034eb0:	ldr	w8, [x20, #0x10]
100034eb4:	cmp	w8, #0x1
100034eb8:	b.lt	0x100034f1c
100034ebc:	ldr	x9, [x20]
100034ec0:	add	x19, x8, #0x1
100034ec4:	mov	w10, #0x90
100034ec8:	umaddl	x8, w8, w10, x9
100034ecc:	sub	x22, x8, #0x90
100034ed0:	b	0x100034ee4
100034ed4:	sub	x19, x19, #0x1
100034ed8:	sub	x22, x22, #0x90
100034edc:	cmp	x19, #0x1
100034ee0:	b.ls	0x100034f1c
100034ee4:	ldr	x0, [x22]
100034ee8:	cbz	x0, 0x100034ed4
100034eec:	ldr	x1, [x21, #0x50]
100034ef0:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034ef4:	cbnz	w0, 0x100034ed4
100034ef8:	ldrb	w8, [x22, #0x51]
100034efc:	tbnz	w8, #0x0, 0x100034348
100034f00:	ldr	w8, [x22, #0x6c]
100034f04:	cmp	w8, #0x1
100034f08:	b.lt	0x100034348
100034f0c:	ldr	w8, [x22, #0x30]
100034f10:	cmp	w8, #0xc
100034f14:	b.eq	0x100034ed4
100034f18:	b	0x100034348
100034f1c:	ldr	x1, [x21, #0x50]
100034f20:	mov	x0, x20
100034f24:	bl	_env_get_function
100034f28:	cbz	x0, 0x10003502c
100034f2c:	mov	x23, x0
100034f30:	bl	_function_signature_from_function
100034f34:	mov	x22, x0
100034f38:	ldr	x24, [x21, #0x48]
100034f3c:	cbz	x24, 0x100034f90
100034f40:	ldr	w19, [x20, #0xc0]
100034f44:	cmp	w19, #0x1
100034f48:	b.lt	0x100034f90
100034f4c:	ldr	x8, [x20, #0xb8]
100034f50:	add	x25, x8, #0x30
100034f54:	b	0x100034f64
100034f58:	add	x25, x25, #0x38
100034f5c:	subs	x19, x19, #0x1
100034f60:	b.eq	0x100034f90
100034f64:	ldur	x0, [x25, #-0x28]
100034f68:	mov	x1, x24
100034f6c:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034f70:	cbnz	w0, 0x100034f58
100034f74:	ldr	x8, [x25]
100034f78:	cbz	x8, 0x100034f58
100034f7c:	mov	x0, x22
100034f80:	bl	_free_function_signature
100034f84:	ldr	x0, [x25]
100034f88:	bl	_copy_function_signature
100034f8c:	mov	x22, x0
100034f90:	ldr	x0, [x20, #0xf0]
100034f94:	ldr	x1, [x23, #0x58]
100034f98:	orr	x8, x0, x1
100034f9c:	cmp	x8, #0x0
100034fa0:	cset	w8, eq
100034fa4:	cbz	x0, 0x100034fb8
100034fa8:	cbz	x1, 0x100034fb8
100034fac:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034fb0:	cmp	w0, #0x0
100034fb4:	cset	w8, eq
100034fb8:	ldr	x9, [x23, #0x38]
100034fbc:	cbnz	x9, 0x100034fc8
100034fc0:	ldrb	w9, [x23, #0x50]
100034fc4:	tbz	w9, #0x0, 0x100035050
100034fc8:	cbz	w8, 0x100034fe0
100034fcc:	ldr	x0, [x23]
100034fd0:	ldr	x21, [x21, #0x50]
100034fd4:	mov	x1, x21
100034fd8:	bl	0x1002ba58c ; symbol stub for: _strcmp
100034fdc:	cbz	w0, 0x100035054
100034fe0:	ldr	x8, [x20, #0x40]
100034fe4:	sub	x8, x23, x8
100034fe8:	asr	x8, x8, #4
100034fec:	mov	x9, #0x8e39
100034ff0:	movk	x9, #0x38e3, lsl #16
100034ff4:	movk	x9, #0xe38e, lsl #32
100034ff8:	movk	x9, #0x8e38, lsl #48
100034ffc:	mul	x8, x8, x9
100035000:	str	x8, [sp]
100035004:	adrp	x2, 652 ; 0x1002c1000
100035008:	add	x2, x2, #0x847 ; literal pool for: "#function:%td"
10003500c:	add	x0, sp, #0xd0
100035010:	mov	w1, #0x40
100035014:	bl	0x1002ba514 ; symbol stub for: _snprintf
100035018:	add	x0, sp, #0xd0
10003501c:	mov	x8, x28
100035020:	mov	x1, x22
100035024:	bl	_create_function
100035028:	b	0x100034dd0
10003502c:	adrp	x8, 838 ; 0x10037b000
100035030:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035034:	ldr	x0, [x8]
100035038:	ldr	x8, [x21, #0x50]
10003503c:	str	x8, [sp]
100035040:	adrp	x1, 652 ; 0x1002c1000
100035044:	add	x1, x1, #0x855 ; literal pool for: "Error: Undefined variable or function '%s'\n"
100035048:	bl	0x1002b9fd4 ; symbol stub for: _fprintf
10003504c:	b	0x100034878
100035050:	ldr	x21, [x21, #0x50]
100035054:	ldur	x8, [x29, #-0x70]
100035058:	adrp	x9, 838 ; 0x10037b000
10003505c:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100035060:	ldr	x9, [x9]
100035064:	cmp	x9, x8
100035068:	b.ne	0x100036a68
10003506c:	mov	x8, x28
100035070:	mov	x0, x21
100035074:	mov	x1, x22
100035078:	add	sp, sp, #0x200
10003507c:	ldp	x29, x30, [sp, #0x60]
100035080:	ldp	x20, x19, [sp, #0x50]
100035084:	ldp	x22, x21, [sp, #0x40]
100035088:	ldp	x24, x23, [sp, #0x30]
10003508c:	ldp	x26, x25, [sp, #0x20]
100035090:	ldp	x28, x27, [sp, #0x10]
100035094:	ldp	d9, d8, [sp], #0x70
100035098:	b	_create_function
10003509c:	str	x25, [sp, #0x50]
1000350a0:	str	x23, [sp, #0x70]
1000350a4:	cbz	w19, 0x1000350d0
1000350a8:	mov	w23, w24
1000350ac:	mov	x25, x27
1000350b0:	ldp	q0, q1, [x25], #0x20
1000350b4:	stp	q0, q1, [sp, #0xd0]
1000350b8:	add	x2, sp, #0xd0
1000350bc:	mov	x0, x20
1000350c0:	mov	x1, x21
1000350c4:	bl	_env_share_value_graph
1000350c8:	subs	x23, x23, #0x1
1000350cc:	b.ne	0x1000350b0
1000350d0:	adrp	x8, 2948 ; 0x100bb9000
1000350d4:	ldr	x9, [x8, #0xc50]
1000350d8:	cbz	x9, 0x1000350e0
1000350dc:	str	x21, [x8, #0xc50]
1000350e0:	adrp	x8, 2948 ; 0x100bb9000
1000350e4:	add	x8, x8, #0xc58
1000350e8:	str	x21, [x8, #0x8]
1000350ec:	ldr	x8, [x8]
1000350f0:	ldr	x23, [sp, #0x70]
1000350f4:	ldr	x25, [sp, #0x50]
1000350f8:	cbz	x8, 0x100035104
1000350fc:	adrp	x8, 2948 ; 0x100bb9000
100035100:	str	x21, [x8, #0xc58]
100035104:	str	x25, [sp, #0x50]
100035108:	stp	x28, x23, [sp, #0x68]
10003510c:	ldrsw	x25, [x21, #0x10]
100035110:	cbz	w19, 0x10003519c
100035114:	mov	x19, #0x0
100035118:	adrp	x28, 2948 ; 0x100bb9000
10003511c:	mov	x23, x27
100035120:	mov	w24, w24
100035124:	b	0x100035150
100035128:	ldp	q0, q1, [x23], #0x20
10003512c:	stp	q0, q1, [sp, #0xd0]
100035130:	add	x4, sp, #0xd0
100035134:	mov	x0, x21
100035138:	mov	w2, #0x15
10003513c:	mov	w3, #0x0
100035140:	bl	_env_define_runtime_var
100035144:	add	x19, x19, #0x1
100035148:	cmp	x24, x19
10003514c:	b.eq	0x10003519c
100035150:	ldr	x8, [x22, #0x20]
100035154:	mov	x1, x26
100035158:	cbz	x8, 0x100035168
10003515c:	ldrsw	x9, [sp, #0xb0]
100035160:	ldr	x8, [x8, x9, lsl #3]
100035164:	ldr	x1, [x8, x19, lsl #3]
100035168:	ldr	x8, [x28, #0xc50]
10003516c:	cmp	x8, x21
100035170:	b.eq	0x100035128
100035174:	ldp	q0, q1, [x23], #0x20
100035178:	stp	q0, q1, [sp, #0xd0]
10003517c:	add	x4, sp, #0xd0
100035180:	mov	x0, x21
100035184:	mov	w2, #0x15
100035188:	mov	w3, #0x0
10003518c:	bl	_env_define_var
100035190:	add	x19, x19, #0x1
100035194:	cmp	x24, x19
100035198:	b.ne	0x100035150
10003519c:	mov	x0, x27
1000351a0:	bl	0x1002ba004 ; symbol stub for: _free
1000351a4:	adrp	x19, 2948 ; 0x100bb9000
1000351a8:	ldr	x23, [x19, #0xc78]
1000351ac:	ldr	x8, [x22, #0x48]
1000351b0:	str	x8, [x19, #0xc78]
1000351b4:	ldr	x8, [x22, #0x8]
1000351b8:	ldrsw	x9, [sp, #0xb0]
1000351bc:	ldr	x1, [x8, x9, lsl #3]
1000351c0:	ldr	x24, [sp, #0x68]
1000351c4:	mov	x0, x24
1000351c8:	mov	x2, x21
1000351cc:	bl	_eval_statement
1000351d0:	str	x23, [x19, #0xc78]
1000351d4:	ldr	w8, [x21, #0x10]
1000351d8:	cmp	w25, w8
1000351dc:	b.ge	0x10003522c
1000351e0:	add	x9, x25, x25, lsl #3
1000351e4:	lsl	x19, x9, #4
1000351e8:	mov	x23, x25
1000351ec:	b	0x100035200
1000351f0:	add	x23, x23, #0x1
1000351f4:	add	x19, x19, #0x90
1000351f8:	cmp	x23, w8, sxtw
1000351fc:	b.ge	0x10003522c
100035200:	ldr	x9, [x21]
100035204:	add	x9, x9, x19
100035208:	ldr	w10, [x9, #0x30]
10003520c:	cmp	w10, #0x9
100035210:	b.ne	0x1000351f0
100035214:	ldp	x0, x22, [x9, #0x40]
100035218:	bl	0x1002ba004 ; symbol stub for: _free
10003521c:	mov	x0, x22
100035220:	bl	_free_function_signature
100035224:	ldr	w8, [x21, #0x10]
100035228:	b	0x1000351f0
10003522c:	mov	x0, x21
100035230:	mov	x1, x25
100035234:	bl	_eval_pop_binding_metadata
100035238:	cmp	x21, x20
10003523c:	b.eq	0x100035274
100035240:	ldp	q0, q1, [x24]
100035244:	stp	q0, q1, [sp, #0xd0]
100035248:	add	x2, sp, #0xd0
10003524c:	mov	x0, x21
100035250:	mov	x1, x20
100035254:	bl	_env_share_value_graph
100035258:	adrp	x8, 2948 ; 0x100bb9000
10003525c:	add	x8, x8, #0xc50
100035260:	ldr	x10, [sp, #0x50]
100035264:	ldr	x9, [sp, #0x70]
100035268:	str	x9, [x8]
10003526c:	ldr	x9, [sp, #0x88]
100035270:	stp	x9, x10, [x8, #0x8]
100035274:	sturh	wzr, [x24, #0x5]
100035278:	b	0x100034dd0
10003527c:	ldr	x0, [sp, #0xc0]
100035280:	mov	x1, x24
100035284:	bl	_discard_partial_owned_array
100035288:	b	0x100034dd0
10003528c:	cmp	w23, #0x1
100035290:	b.gt	0x100035558
100035294:	cbz	w23, 0x100034790
100035298:	cmp	w23, #0x1
10003529c:	b.ne	0x10003576c
1000352a0:	ldr	d0, [x19, #0x10]
1000352a4:	ldr	x8, [x0, #0x10]
1000352a8:	str	d0, [x8]
1000352ac:	b	0x10003479c
1000352b0:	adrp	x8, 838 ; 0x10037b000
1000352b4:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
1000352b8:	ldr	x3, [x8]
1000352bc:	adrp	x0, 652 ; 0x1002c1000
1000352c0:	add	x0, x0, #0xa56 ; literal pool for: "Error: Cannot access field on non-struct value\n"
1000352c4:	mov	w1, #0x2f
1000352c8:	b	0x100034310
1000352cc:	ldr	x8, [x21, #0x50]
1000352d0:	ldr	x22, [x8, #0x50]
1000352d4:	cbz	x22, 0x100036a84
1000352d8:	mov	x0, x20
1000352dc:	mov	x1, x22
1000352e0:	bl	_env_get_enum
1000352e4:	cbz	x0, 0x1000344f8
1000352e8:	mov	x23, x0
1000352ec:	ldr	x19, [x0, #0x10]
1000352f0:	cbz	x19, 0x1000344f8
1000352f4:	ldr	x20, [x21, #0x58]
1000352f8:	cbz	x20, 0x100036ad8
1000352fc:	ldr	w24, [x23, #0x20]
100035300:	cmp	w24, #0x1
100035304:	b.lt	0x100035790
100035308:	mov	x21, #0x0
10003530c:	b	0x10003531c
100035310:	add	x21, x21, #0x1
100035314:	cmp	x24, x21
100035318:	b.eq	0x100035790
10003531c:	ldr	x0, [x19, x21, lsl #3]
100035320:	cbz	x0, 0x100035310
100035324:	mov	x1, x20
100035328:	bl	0x1002ba58c ; symbol stub for: _strcmp
10003532c:	cbnz	w0, 0x100035310
100035330:	ldr	x8, [x23, #0x18]
100035334:	cbz	x8, 0x10003533c
100035338:	ldr	x21, [x8, x21, lsl #3]
10003533c:	ldur	x8, [x29, #-0x70]
100035340:	adrp	x9, 838 ; 0x10037b000
100035344:	ldr	x9, [x9, #0x678] ; literal pool symbol address: ___stack_chk_guard
100035348:	ldr	x9, [x9]
10003534c:	cmp	x9, x8
100035350:	b.ne	0x100036a68
100035354:	mov	x8, x28
100035358:	mov	x0, x21
10003535c:	b	0x100032db8
100035360:	mov	x25, #0x0
100035364:	ldr	x4, [x21, #0x58]
100035368:	add	x1, sp, #0xd0
10003536c:	mov	x0, x28
100035370:	mov	x2, x26
100035374:	mov	x3, x22
100035378:	mov	x5, x25
10003537c:	ldr	x19, [sp, #0x88]
100035380:	mov	x6, x19
100035384:	bl	_eval_create_union
100035388:	ldr	x0, [x21, #0x60]
10003538c:	mov	x1, x25
100035390:	mov	x2, x24
100035394:	bl	_discard_record_literal_inputs
100035398:	mov	x0, x25
10003539c:	mov	x1, x19
1000353a0:	bl	_eval_discard_callable_values
1000353a4:	cbnz	x25, 0x10003554c
1000353a8:	b	0x100034dd0
1000353ac:	adrp	x8, 838 ; 0x10037b000
1000353b0:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
1000353b4:	ldr	x3, [x8]
1000353b8:	adrp	x0, 652 ; 0x1002c1000
1000353bc:	add	x0, x0, #0xdd2 ; literal pool for: "Error: Unary minus requires numeric argument\n"
1000353c0:	mov	w1, #0x2d
1000353c4:	b	0x100034310
1000353c8:	ldr	x8, [sp, #0xe0]
1000353cc:	neg	x0, x8
1000353d0:	mov	x8, x28
1000353d4:	bl	_create_int
1000353d8:	b	0x100034dd0
1000353dc:	ldr	x19, [sp, #0xe0]
1000353e0:	cbz	x19, 0x100034dc8
1000353e4:	ldr	w8, [x19]
1000353e8:	cmp	w8, #0x1
1000353ec:	b.eq	0x100035890
1000353f0:	cbnz	w8, 0x1000356ac
1000353f4:	ldr	w2, [x19, #0x4]
1000353f8:	mov	x0, x28
1000353fc:	mov	w1, #0x0
100035400:	mov	x3, x2
100035404:	bl	_eval_create_array
100035408:	ldr	w12, [x19, #0x4]
10003540c:	cmp	w12, #0x1
100035410:	b.lt	0x100034dd0
100035414:	mov	x10, #0x0
100035418:	ldr	x8, [x19, #0x10]
10003541c:	sub	x9, x12, #0x1
100035420:	mov	x11, #-0x5555555555555556
100035424:	movk	x11, #0xaaab
100035428:	umulh	x11, x9, x11
10003542c:	lsr	x11, x11, #2
100035430:	mov	w13, #0x6
100035434:	msub	x9, x11, x13, x9
100035438:	add	x11, x9, #0x1
10003543c:	cmp	x11, #0x6
100035440:	csinc	x9, xzr, x9, eq
100035444:	cmp	w12, #0x6
100035448:	b.lo	0x1000354f8
10003544c:	mov	x10, #0x0
100035450:	sub	x12, x12, x9
100035454:	add	x13, x8, #0x18
100035458:	ldur	x14, [x13, #-0x18]
10003545c:	neg	x14, x14
100035460:	ldr	x15, [x28, #0x10]
100035464:	ldr	x15, [x15, #0x10]
100035468:	lsl	x16, x10, #3
10003546c:	str	x14, [x15, x16]
100035470:	ldur	x14, [x13, #-0x10]
100035474:	neg	x14, x14
100035478:	ldr	x15, [x28, #0x10]
10003547c:	ldr	x15, [x15, #0x10]
100035480:	add	x15, x15, x16
100035484:	str	x14, [x15, #0x8]
100035488:	ldur	x14, [x13, #-0x8]
10003548c:	neg	x14, x14
100035490:	ldr	x15, [x28, #0x10]
100035494:	ldr	x15, [x15, #0x10]
100035498:	add	x15, x15, x16
10003549c:	str	x14, [x15, #0x10]
1000354a0:	ldr	x14, [x13]
1000354a4:	neg	x14, x14
1000354a8:	ldr	x15, [x28, #0x10]
1000354ac:	ldr	x15, [x15, #0x10]
1000354b0:	add	x15, x15, x16
1000354b4:	str	x14, [x15, #0x18]
1000354b8:	ldr	x14, [x13, #0x8]
1000354bc:	neg	x14, x14
1000354c0:	ldr	x15, [x28, #0x10]
1000354c4:	ldr	x15, [x15, #0x10]
1000354c8:	add	x15, x15, x16
1000354cc:	str	x14, [x15, #0x20]
1000354d0:	ldr	x14, [x13, #0x10]
1000354d4:	neg	x14, x14
1000354d8:	ldr	x15, [x28, #0x10]
1000354dc:	ldr	x15, [x15, #0x10]
1000354e0:	add	x15, x15, x16
1000354e4:	str	x14, [x15, #0x28]
1000354e8:	add	x10, x10, #0x6
1000354ec:	add	x13, x13, #0x30
1000354f0:	cmp	x12, x10
1000354f4:	b.ne	0x100035458
1000354f8:	cmp	x11, #0x6
1000354fc:	b.eq	0x100034dd0
100035500:	lsl	x10, x10, #3
100035504:	ldr	x11, [x8, x10]
100035508:	neg	x11, x11
10003550c:	ldr	x12, [x28, #0x10]
100035510:	ldr	x12, [x12, #0x10]
100035514:	str	x11, [x12, x10]
100035518:	add	x10, x10, #0x8
10003551c:	subs	x9, x9, #0x1
100035520:	b.ne	0x100035504
100035524:	b	0x100034dd0
100035528:	ldp	q0, q1, [x19]
10003552c:	stp	q0, q1, [x28]
100035530:	ldr	x0, [x21, #0x60]
100035534:	mov	x1, x25
100035538:	mov	x2, x23
10003553c:	bl	_discard_record_literal_inputs
100035540:	mov	x0, x25
100035544:	mov	x1, x23
100035548:	bl	_eval_discard_callable_values
10003554c:	mov	x0, x25
100035550:	bl	0x1002ba004 ; symbol stub for: _free
100035554:	b	0x100034dd0
100035558:	cmp	w23, #0x2
10003555c:	b.eq	0x10003572c
100035560:	cmp	w23, #0x3
100035564:	b.ne	0x10003576c
100035568:	ldr	x8, [x19, #0x10]
10003556c:	mov	x19, x0
100035570:	mov	x0, x8
100035574:	bl	0x1002ba5b0 ; symbol stub for: _strdup
100035578:	ldr	x8, [x19, #0x10]
10003557c:	str	x0, [x8]
100035580:	b	0x10003479c
100035584:	cmp	w23, #0x4
100035588:	b.eq	0x10003574c
10003558c:	cmp	w23, #0x6
100035590:	b.ne	0x10003576c
100035594:	ldr	x8, [x19, #0x10]
100035598:	ldp	x1, x2, [x8]
10003559c:	ldr	x3, [x8, #0x10]
1000355a0:	ldr	w4, [x8, #0x18]
1000355a4:	sub	x0, x29, #0x90
1000355a8:	bl	_eval_create_struct
1000355ac:	ldur	x8, [x29, #-0x80]
1000355b0:	ldr	x9, [sp, #0xc0]
1000355b4:	ldr	x9, [x9, #0x10]
1000355b8:	str	x8, [x9]
1000355bc:	ldr	x0, [x21, #0x50]
1000355c0:	mov	x1, x19
1000355c4:	mov	w2, #0x1
1000355c8:	bl	_discard_record_literal_inputs
1000355cc:	b	0x10003479c
1000355d0:	ldp	q0, q1, [sp, #0xb0]
1000355d4:	stp	q0, q1, [x29, #-0x90]
1000355d8:	sub	x1, x29, #0x90
1000355dc:	b	0x100034354
1000355e0:	cbz	w10, 0x100035ae4
1000355e4:	mov	x19, x28
1000355e8:	cmp	w8, #0x5
1000355ec:	b.ne	0x1000359f4
1000355f0:	cmp	w9, #0x5
1000355f4:	b.ne	0x1000359f4
1000355f8:	ldr	x20, [sp, #0xe0]
1000355fc:	cbz	x20, 0x100036ae0
100035600:	ldr	x21, [sp, #0xc0]
100035604:	cbz	x21, 0x100036ae0
100035608:	mov	x0, x20
10003560c:	bl	_dyn_array_length
100035610:	mov	x23, x0
100035614:	mov	x0, x21
100035618:	bl	_dyn_array_length
10003561c:	cmp	x23, x0
100035620:	b.ne	0x100035c64
100035624:	mov	x0, x20
100035628:	bl	_dyn_array_get_elem_type
10003562c:	mov	x23, x0
100035630:	mov	x0, x21
100035634:	bl	_dyn_array_get_elem_type
100035638:	cmp	w23, w0
10003563c:	b.ne	0x100035d84
100035640:	mov	x0, x20
100035644:	mov	x1, x21
100035648:	mov	x2, x22
10003564c:	bl	_eval_dyn_array_binop
100035650:	cbnz	x0, 0x100035acc
100035654:	adrp	x8, 838 ; 0x10037b000
100035658:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
10003565c:	ldr	x3, [x8]
100035660:	adrp	x0, 652 ; 0x1002c1000
100035664:	add	x0, x0, #0xe99 ; literal pool for: "Error: Array mismatch in operator\n"
100035668:	mov	w1, #0x22
10003566c:	b	0x100036168
100035670:	cmp	w9, #0x1
100035674:	b.ne	0x100035844
100035678:	cmp	w8, #0x1
10003567c:	b.ne	0x100035844
100035680:	ldr	d0, [sp, #0xe0]
100035684:	ldr	d1, [sp, #0xc0]
100035688:	fcmp	d0, d1
10003568c:	cset	w8, gt
100035690:	cset	w9, ge
100035694:	cmp	w22, #0x42
100035698:	csel	w8, w8, w9, eq
10003569c:	fcmp	d0, d1
1000356a0:	cset	w9, mi
1000356a4:	cset	w10, ls
1000356a8:	b	0x10003587c
1000356ac:	adrp	x8, 838 ; 0x10037b000
1000356b0:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
1000356b4:	ldr	x3, [x8]
1000356b8:	adrp	x0, 652 ; 0x1002c1000
1000356bc:	add	x0, x0, #0xd9a ; literal pool for: "Error: Unary minus requires array<int> or array<float>\n"
1000356c0:	mov	w1, #0x37
1000356c4:	b	0x100034310
1000356c8:	adrp	x8, 838 ; 0x10037b000
1000356cc:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
1000356d0:	ldr	x3, [x8]
1000356d4:	adrp	x0, 655 ; 0x1002c4000
1000356d8:	add	x0, x0, #0x418 ; literal pool for: "I require a checked integer at a byte record field.\n"
1000356dc:	mov	w1, #0x34
1000356e0:	mov	w2, #0x1
1000356e4:	bl	0x1002ba04c ; symbol stub for: _fwrite
1000356e8:	ldr	x22, [sp, #0x40]
1000356ec:	ldr	x8, [sp, #0x20]
1000356f0:	add	x20, x22, x8, lsl #5
1000356f4:	ldr	x8, [sp, #0x70]
1000356f8:	sub	w19, w26, w8
1000356fc:	add	w1, w19, #0x1
100035700:	mov	x0, x20
100035704:	bl	_eval_discard_callable_values
100035708:	ldr	x0, [x21, #0x60]
10003570c:	add	w2, w19, #0x1
100035710:	mov	x1, x20
100035714:	bl	_discard_record_literal_inputs
100035718:	ldr	x0, [sp, #0x38]
10003571c:	bl	0x1002ba004 ; symbol stub for: _free
100035720:	mov	x0, x22
100035724:	bl	0x1002ba004 ; symbol stub for: _free
100035728:	b	0x100034660
10003572c:	ldrb	w8, [x19, #0x10]
100035730:	ldr	x9, [x0, #0x10]
100035734:	strb	w8, [x9]
100035738:	b	0x10003479c
10003573c:	ldr	x8, [x0, #0x10]
100035740:	ldp	q0, q1, [sp, #0xd0]
100035744:	stp	q0, q1, [x8]
100035748:	b	0x10003479c
10003574c:	sub	w8, w8, #0x6
100035750:	cmn	w8, #0x2
100035754:	b.lo	0x100036b00
100035758:	ldr	x8, [x0, #0x10]
10003575c:	ldp	q0, q1, [sp, #0xd0]
100035760:	stp	q0, q1, [x8]
100035764:	mov	w23, #0x4
100035768:	b	0x10003479c
10003576c:	adrp	x8, 838 ; 0x10037b000
100035770:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035774:	ldr	x3, [x8]
100035778:	adrp	x0, 652 ; 0x1002c1000
10003577c:	add	x0, x0, #0x91d ; literal pool for: "Error: Unsupported array element type\n"
100035780:	mov	w1, #0x26
100035784:	mov	w2, #0x1
100035788:	bl	0x1002ba04c ; symbol stub for: _fwrite
10003578c:	b	0x10003479c
100035790:	adrp	x8, 838 ; 0x10037b000
100035794:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035798:	ldr	x0, [x8]
10003579c:	stp	x22, x20, [sp]
1000357a0:	adrp	x1, 652 ; 0x1002c1000
1000357a4:	add	x1, x1, #0xa30 ; literal pool for: "Error: Enum '%s' has no variant '%s'\n"
1000357a8:	bl	_safe_fprintf
1000357ac:	b	0x100034878
1000357b0:	str	x28, [sp, #0x68]
1000357b4:	cmp	w8, #0x1
1000357b8:	b.ne	0x1000359c4
1000357bc:	cmp	w9, #0x1
1000357c0:	b.ne	0x1000359c4
1000357c4:	movi.2d	v0, #0000000000000000
1000357c8:	cmp	w22, #0x3a
1000357cc:	b.gt	0x100035a7c
1000357d0:	cmp	w22, #0x39
1000357d4:	b.eq	0x100035f2c
1000357d8:	cmp	w22, #0x3a
1000357dc:	b.ne	0x100035f60
1000357e0:	ldr	d0, [sp, #0xe0]
1000357e4:	ldr	d1, [sp, #0xc0]
1000357e8:	fsub	d0, d0, d1
1000357ec:	b	0x100035f48
1000357f0:	mov	w0, #0x2
1000357f4:	bl	_dyn_array_new
1000357f8:	mov	x22, x0
1000357fc:	cmp	x21, #0x1
100035800:	b.lt	0x10003582c
100035804:	mov	x23, #0x0
100035808:	mov	x0, x20
10003580c:	mov	x1, x23
100035810:	bl	_dyn_array_get_float
100035814:	fneg	d0, d0
100035818:	mov	x0, x22
10003581c:	bl	_dyn_array_push_float
100035820:	add	x23, x23, #0x1
100035824:	cmp	x21, x23
100035828:	b.ne	0x100035808
10003582c:	mov	w8, #0x5
100035830:	str	w8, [x28]
100035834:	strh	wzr, [x28, #0x4]
100035838:	strb	wzr, [x28, #0x6]
10003583c:	str	x22, [x28, #0x10]
100035840:	b	0x100034dd0
100035844:	cbnz	w9, 0x100035a30
100035848:	cmp	w8, #0x1
10003584c:	b.ne	0x100035a30
100035850:	ldr	d0, [sp, #0xe0]
100035854:	scvtf	d0, d0
100035858:	ldr	d1, [sp, #0xc0]
10003585c:	fcmp	d1, d0
100035860:	cset	w8, mi
100035864:	cset	w9, ls
100035868:	cmp	w22, #0x42
10003586c:	csel	w8, w8, w9, eq
100035870:	fcmp	d1, d0
100035874:	cset	w9, gt
100035878:	cset	w10, ge
10003587c:	cmp	w22, #0x40
100035880:	csel	w9, w9, w10, eq
100035884:	cmp	w22, #0x41
100035888:	csel	w0, w8, w9, gt
10003588c:	b	0x1000367b0
100035890:	ldr	w2, [x19, #0x4]
100035894:	mov	x0, x28
100035898:	mov	w1, #0x1
10003589c:	mov	x3, x2
1000358a0:	bl	_eval_create_array
1000358a4:	ldr	w12, [x19, #0x4]
1000358a8:	cmp	w12, #0x1
1000358ac:	b.lt	0x100034dd0
1000358b0:	mov	x10, #0x0
1000358b4:	ldr	x8, [x19, #0x10]
1000358b8:	sub	x9, x12, #0x1
1000358bc:	mov	x11, #-0x5555555555555556
1000358c0:	movk	x11, #0xaaab
1000358c4:	umulh	x11, x9, x11
1000358c8:	lsr	x11, x11, #2
1000358cc:	mov	w13, #0x6
1000358d0:	msub	x9, x11, x13, x9
1000358d4:	add	x11, x9, #0x1
1000358d8:	cmp	x11, #0x6
1000358dc:	csinc	x9, xzr, x9, eq
1000358e0:	cmp	w12, #0x6
1000358e4:	b.lo	0x100035994
1000358e8:	mov	x10, #0x0
1000358ec:	sub	x12, x12, x9
1000358f0:	add	x13, x8, #0x18
1000358f4:	ldur	d0, [x13, #-0x18]
1000358f8:	fneg	d0, d0
1000358fc:	ldr	x14, [x28, #0x10]
100035900:	ldr	x14, [x14, #0x10]
100035904:	lsl	x15, x10, #3
100035908:	str	d0, [x14, x15]
10003590c:	ldur	d0, [x13, #-0x10]
100035910:	fneg	d0, d0
100035914:	ldr	x14, [x28, #0x10]
100035918:	ldr	x14, [x14, #0x10]
10003591c:	add	x14, x14, x15
100035920:	str	d0, [x14, #0x8]
100035924:	ldur	d0, [x13, #-0x8]
100035928:	fneg	d0, d0
10003592c:	ldr	x14, [x28, #0x10]
100035930:	ldr	x14, [x14, #0x10]
100035934:	add	x14, x14, x15
100035938:	str	d0, [x14, #0x10]
10003593c:	ldr	d0, [x13]
100035940:	fneg	d0, d0
100035944:	ldr	x14, [x28, #0x10]
100035948:	ldr	x14, [x14, #0x10]
10003594c:	add	x14, x14, x15
100035950:	str	d0, [x14, #0x18]
100035954:	ldr	d0, [x13, #0x8]
100035958:	fneg	d0, d0
10003595c:	ldr	x14, [x28, #0x10]
100035960:	ldr	x14, [x14, #0x10]
100035964:	add	x14, x14, x15
100035968:	str	d0, [x14, #0x20]
10003596c:	ldr	d0, [x13, #0x10]
100035970:	fneg	d0, d0
100035974:	ldr	x14, [x28, #0x10]
100035978:	ldr	x14, [x14, #0x10]
10003597c:	add	x14, x14, x15
100035980:	str	d0, [x14, #0x28]
100035984:	add	x10, x10, #0x6
100035988:	add	x13, x13, #0x30
10003598c:	cmp	x12, x10
100035990:	b.ne	0x1000358f4
100035994:	cmp	x11, #0x6
100035998:	b.eq	0x100034dd0
10003599c:	lsl	x10, x10, #3
1000359a0:	ldr	d0, [x8, x10]
1000359a4:	fneg	d0, d0
1000359a8:	ldr	x11, [x28, #0x10]
1000359ac:	ldr	x11, [x11, #0x10]
1000359b0:	str	d0, [x11, x10]
1000359b4:	add	x10, x10, #0x8
1000359b8:	subs	x9, x9, #0x1
1000359bc:	b.ne	0x1000359a0
1000359c0:	b	0x100034dd0
1000359c4:	cmp	w8, #0x3
1000359c8:	b.ne	0x100036390
1000359cc:	cmp	w9, #0x3
1000359d0:	b.ne	0x100036390
1000359d4:	cmp	w22, #0x39
1000359d8:	b.ne	0x100035d60
1000359dc:	ldr	x20, [sp, #0xe0]
1000359e0:	cbz	x20, 0x1000360d8
1000359e4:	mov	x0, x20
1000359e8:	bl	0x1002ba5c8 ; symbol stub for: _strlen
1000359ec:	mov	x22, x0
1000359f0:	b	0x1000360dc
1000359f4:	cmp	w8, #0x5
1000359f8:	b.ne	0x100035aa4
1000359fc:	ldr	x0, [sp, #0xe0]
100035a00:	ldp	q0, q1, [sp, #0xb0]
100035a04:	stp	q0, q1, [x29, #-0x90]
100035a08:	sub	x1, x29, #0x90
100035a0c:	mov	x2, x22
100035a10:	bl	_eval_dyn_array_scalar_right
100035a14:	cbnz	x0, 0x100035acc
100035a18:	adrp	x8, 838 ; 0x10037b000
100035a1c:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035a20:	ldr	x3, [x8]
100035a24:	adrp	x0, 652 ; 0x1002c1000
100035a28:	add	x0, x0, #0xebc ; literal pool for: "Error: Type mismatch in array-scalar operator\n"
100035a2c:	b	0x100036164
100035a30:	cmp	w9, #0x1
100035a34:	b.ne	0x100036394
100035a38:	cbnz	w8, 0x100036394
100035a3c:	ldr	d0, [sp, #0xc0]
100035a40:	scvtf	d0, d0
100035a44:	ldr	d1, [sp, #0xe0]
100035a48:	fcmp	d1, d0
100035a4c:	cset	w8, gt
100035a50:	cset	w9, ge
100035a54:	cmp	w22, #0x42
100035a58:	csel	w8, w8, w9, eq
100035a5c:	fcmp	d1, d0
100035a60:	b	0x1000356a0
100035a64:	cmp	w22, #0x39
100035a68:	b.ne	0x100035d50
100035a6c:	ldr	x8, [sp, #0xe0]
100035a70:	ldr	x9, [sp, #0xc0]
100035a74:	add	x0, x9, x8
100035a78:	b	0x1000353d0
100035a7c:	cmp	w22, #0x3b
100035a80:	b.eq	0x100035f3c
100035a84:	cmp	w22, #0x3c
100035a88:	b.ne	0x100035f60
100035a8c:	ldr	d1, [sp, #0xc0]
100035a90:	fcmp	d1, #0.0
100035a94:	b.eq	0x100035f60
100035a98:	ldr	d0, [sp, #0xe0]
100035a9c:	fdiv	d0, d0, d1
100035aa0:	b	0x100035f48
100035aa4:	cmp	w9, #0x5
100035aa8:	mov	x28, x19
100035aac:	b.ne	0x100035ae4
100035ab0:	ldr	x1, [sp, #0xc0]
100035ab4:	ldp	q0, q1, [sp, #0xd0]
100035ab8:	stp	q0, q1, [x29, #-0x90]
100035abc:	sub	x0, x29, #0x90
100035ac0:	mov	x2, x22
100035ac4:	bl	_eval_dyn_array_scalar_left
100035ac8:	cbz	x0, 0x100036150
100035acc:	mov	w8, #0x5
100035ad0:	str	w8, [x19]
100035ad4:	strh	wzr, [x19, #0x4]
100035ad8:	strb	wzr, [x19, #0x6]
100035adc:	str	x0, [x19, #0x10]
100035ae0:	b	0x100034dd0
100035ae4:	str	x28, [sp, #0x68]
100035ae8:	cmp	w8, #0x4
100035aec:	b.ne	0x100035b70
100035af0:	cmp	w9, #0x4
100035af4:	b.ne	0x100035b70
100035af8:	ldr	x26, [sp, #0xe0]
100035afc:	cbz	x26, 0x100035bd0
100035b00:	ldr	x27, [sp, #0xc0]
100035b04:	cbz	x27, 0x100035bd0
100035b08:	ldr	w2, [x26, #0x4]
100035b0c:	ldr	w8, [x27, #0x4]
100035b10:	cmp	w2, w8
100035b14:	b.ne	0x100035bd0
100035b18:	ldr	w1, [x26]
100035b1c:	ldr	w8, [x27]
100035b20:	cmp	w1, w8
100035b24:	b.ne	0x100035bd0
100035b28:	sub	x0, x29, #0x90
100035b2c:	mov	x3, x2
100035b30:	bl	_eval_create_array
100035b34:	ldr	w8, [x26, #0x4]
100035b38:	str	x8, [sp, #0x70]
100035b3c:	cmp	w8, #0x1
100035b40:	b.lt	0x1000360c8
100035b44:	ldr	w8, [x26]
100035b48:	str	w8, [sp, #0x88]
100035b4c:	cmp	w8, #0x3
100035b50:	b.hi	0x100036a4c
100035b54:	ldr	w8, [sp, #0x88]
100035b58:	cmp	w8, #0x2
100035b5c:	b.eq	0x100036a4c
100035b60:	mov	x19, #0x0
100035b64:	mov	x8, #0x7ff8000000000000
100035b68:	fmov	d8, x8
100035b6c:	b	0x100035dd4
100035b70:	cmp	w8, #0x4
100035b74:	b.ne	0x100035bec
100035b78:	cmp	w9, #0x3
100035b7c:	b.hi	0x100035bec
100035b80:	cmp	w9, #0x2
100035b84:	b.eq	0x100035bec
100035b88:	ldr	x19, [sp, #0xe0]
100035b8c:	cbz	x19, 0x100034660
100035b90:	ldr	w8, [x19]
100035b94:	orr	w10, w8, w9
100035b98:	cbnz	w10, 0x100035ffc
100035b9c:	ldr	w2, [x19, #0x4]
100035ba0:	ldr	x20, [sp, #0x68]
100035ba4:	mov	x0, x20
100035ba8:	mov	w1, #0x0
100035bac:	mov	x3, x2
100035bb0:	bl	_eval_create_array
100035bb4:	ldr	w10, [x19, #0x4]
100035bb8:	cmp	w10, #0x1
100035bbc:	b.lt	0x100034dd0
100035bc0:	mov	x9, #0x0
100035bc4:	ldr	x8, [x19, #0x10]
100035bc8:	lsl	x10, x10, #3
100035bcc:	b	0x100035ca0
100035bd0:	adrp	x8, 838 ; 0x10037b000
100035bd4:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035bd8:	ldr	x3, [x8]
100035bdc:	adrp	x0, 652 ; 0x1002c1000
100035be0:	add	x0, x0, #0xe99 ; literal pool for: "Error: Array mismatch in operator\n"
100035be4:	mov	w1, #0x22
100035be8:	b	0x100035d78
100035bec:	cmp	w9, #0x4
100035bf0:	ldr	x28, [sp, #0x68]
100035bf4:	b.ne	0x1000345fc
100035bf8:	cmp	w8, #0x3
100035bfc:	b.hi	0x100036390
100035c00:	cmp	w8, #0x2
100035c04:	b.eq	0x100036390
100035c08:	ldr	x19, [sp, #0xc0]
100035c0c:	cbz	x19, 0x100034660
100035c10:	ldr	w9, [x19]
100035c14:	orr	w10, w9, w8
100035c18:	cbz	w10, 0x10003622c
100035c1c:	cmp	w8, #0x1
100035c20:	b.ne	0x1000362dc
100035c24:	cmp	w9, #0x1
100035c28:	b.ne	0x1000362dc
100035c2c:	ldr	w2, [x19, #0x4]
100035c30:	ldr	x0, [sp, #0x68]
100035c34:	mov	w1, #0x1
100035c38:	mov	x3, x2
100035c3c:	bl	_eval_create_array
100035c40:	ldr	w10, [x19, #0x4]
100035c44:	cmp	w10, #0x1
100035c48:	b.lt	0x100034dd0
100035c4c:	mov	x9, #0x0
100035c50:	ldr	x8, [x19, #0x10]
100035c54:	lsl	x10, x10, #3
100035c58:	mov	x11, #0x7ff8000000000000
100035c5c:	fmov	d0, x11
100035c60:	b	0x100035f9c
100035c64:	adrp	x8, 838 ; 0x10037b000
100035c68:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035c6c:	ldr	x3, [x8]
100035c70:	adrp	x0, 652 ; 0x1002c1000
100035c74:	add	x0, x0, #0xe3f ; literal pool for: "Error: Array length mismatch in operator\n"
100035c78:	mov	w1, #0x29
100035c7c:	b	0x100036168
100035c80:	mul	x11, x12, x11
100035c84:	ldr	x20, [sp, #0x68]
100035c88:	ldr	x12, [x20, #0x10]
100035c8c:	ldr	x12, [x12, #0x10]
100035c90:	str	x11, [x12, x9]
100035c94:	add	x9, x9, #0x8
100035c98:	cmp	x10, x9
100035c9c:	b.eq	0x100034dd0
100035ca0:	ldr	x11, [x8, x9]
100035ca4:	ldr	x12, [sp, #0xc0]
100035ca8:	cmp	w22, #0x3a
100035cac:	b.le	0x100035cd4
100035cb0:	cmp	w22, #0x3b
100035cb4:	b.eq	0x100035c80
100035cb8:	cmp	w22, #0x3c
100035cbc:	b.eq	0x100035d08
100035cc0:	cmp	w22, #0x3d
100035cc4:	b.ne	0x100035d10
100035cc8:	sdiv	x13, x11, x12
100035ccc:	msub	x11, x13, x12, x11
100035cd0:	b	0x100035c84
100035cd4:	add	x13, x12, x11
100035cd8:	sub	x11, x11, x12
100035cdc:	cmp	w22, #0x3a
100035ce0:	csel	x11, x11, xzr, eq
100035ce4:	cmp	w22, #0x39
100035ce8:	csel	x11, x13, x11, eq
100035cec:	ldr	x12, [x20, #0x10]
100035cf0:	ldr	x12, [x12, #0x10]
100035cf4:	str	x11, [x12, x9]
100035cf8:	add	x9, x9, #0x8
100035cfc:	cmp	x10, x9
100035d00:	b.ne	0x100035ca0
100035d04:	b	0x100034dd0
100035d08:	sdiv	x11, x11, x12
100035d0c:	b	0x100035c84
100035d10:	mov	x11, #0x0
100035d14:	b	0x100035c84
100035d18:	ldr	x8, [sp, #0xe0]
100035d1c:	ldr	x9, [sp, #0xc0]
100035d20:	mul	x0, x9, x8
100035d24:	b	0x1000353d0
100035d28:	ldr	x8, [sp, #0xc0]
100035d2c:	cbz	x8, 0x100035d48
100035d30:	ldr	x9, [sp, #0xe0]
100035d34:	cmn	x8, #0x1
100035d38:	b.ne	0x100035ff0
100035d3c:	mov	x10, #-0x8000000000000000
100035d40:	cmp	x9, x10
100035d44:	b.ne	0x100035ff0
100035d48:	mov	x0, #0x0
100035d4c:	b	0x1000353d0
100035d50:	ldr	x8, [sp, #0xe0]
100035d54:	ldr	x9, [sp, #0xc0]
100035d58:	sub	x0, x8, x9
100035d5c:	b	0x1000353d0
100035d60:	adrp	x8, 838 ; 0x10037b000
100035d64:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035d68:	ldr	x3, [x8]
100035d6c:	adrp	x0, 652 ; 0x1002c1000
100035d70:	add	x0, x0, #0xfab ; literal pool for: "Error: Strings only support + operator\n"
100035d74:	mov	w1, #0x27
100035d78:	mov	w2, #0x1
100035d7c:	bl	0x1002ba04c ; symbol stub for: _fwrite
100035d80:	b	0x100034660
100035d84:	adrp	x8, 838 ; 0x10037b000
100035d88:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100035d8c:	ldr	x3, [x8]
100035d90:	adrp	x0, 652 ; 0x1002c1000
100035d94:	add	x0, x0, #0xe69 ; literal pool for: "Error: Array element type mismatch in operator\n"
100035d98:	mov	w1, #0x2f
100035d9c:	b	0x100036168
100035da0:	add	x10, x9, x8
100035da4:	sub	x8, x8, x9
100035da8:	cmp	w22, #0x3a
100035dac:	csel	x8, x8, xzr, eq
100035db0:	cmp	w22, #0x39
100035db4:	csel	x8, x10, x8, eq
100035db8:	ldur	x9, [x29, #-0x80]
100035dbc:	ldr	x9, [x9, #0x10]
100035dc0:	str	x8, [x9, x19, lsl #3]
100035dc4:	add	x19, x19, #0x1
100035dc8:	ldr	x8, [sp, #0x70]
100035dcc:	cmp	x8, x19
100035dd0:	b.eq	0x1000360c8
100035dd4:	ldr	w8, [sp, #0x88]
100035dd8:	cmp	w8, #0x1
100035ddc:	b.eq	0x100035e24
100035de0:	ldr	w8, [sp, #0x88]
100035de4:	cbnz	w8, 0x100035e58
100035de8:	ldr	x8, [x26, #0x10]
100035dec:	ldr	x8, [x8, x19, lsl #3]
100035df0:	ldr	x9, [x27, #0x10]
100035df4:	ldr	x9, [x9, x19, lsl #3]
100035df8:	cmp	w22, #0x3a
100035dfc:	b.le	0x100035da0
100035e00:	cmp	w22, #0x3b
100035e04:	b.eq	0x100035f14
100035e08:	cmp	w22, #0x3c
100035e0c:	b.eq	0x100035f1c
100035e10:	cmp	w22, #0x3d
100035e14:	b.ne	0x100035f24
100035e18:	sdiv	x10, x8, x9
100035e1c:	msub	x8, x10, x9, x8
100035e20:	b	0x100035db8
100035e24:	ldr	x8, [x26, #0x10]
100035e28:	ldr	d1, [x8, x19, lsl #3]
100035e2c:	ldr	x8, [x27, #0x10]
100035e30:	ldr	d2, [x8, x19, lsl #3]
100035e34:	movi.2d	v0, #0000000000000000
100035e38:	cmp	w22, #0x3a
100035e3c:	b.gt	0x100035ec8
100035e40:	cmp	w22, #0x39
100035e44:	b.eq	0x100035ee8
100035e48:	cmp	w22, #0x3a
100035e4c:	b.ne	0x100035f04
100035e50:	fsub	d0, d1, d2
100035e54:	b	0x100035ef4
100035e58:	cmp	w22, #0x39
100035e5c:	b.ne	0x100036a30
100035e60:	ldr	x8, [x26, #0x10]
100035e64:	ldr	x20, [x8, x19, lsl #3]
100035e68:	ldr	x8, [x27, #0x10]
100035e6c:	ldr	x21, [x8, x19, lsl #3]
100035e70:	mov	x0, x20
100035e74:	bl	0x1002ba5c8 ; symbol stub for: _strlen
100035e78:	mov	x23, x0
100035e7c:	mov	x0, x21
100035e80:	bl	0x1002ba5c8 ; symbol stub for: _strlen
100035e84:	mov	x24, x0
100035e88:	add	x28, x0, x23
100035e8c:	add	x0, x28, #0x1
100035e90:	bl	0x1002ba130 ; symbol stub for: _malloc
100035e94:	mov	x25, x0
100035e98:	mov	x1, x20
100035e9c:	mov	x2, x23
100035ea0:	bl	0x1002ba154 ; symbol stub for: _memcpy
100035ea4:	add	x0, x25, x23
100035ea8:	mov	x1, x21
100035eac:	mov	x2, x24
100035eb0:	bl	0x1002ba154 ; symbol stub for: _memcpy
100035eb4:	strb	wzr, [x25, x28]
100035eb8:	ldur	x8, [x29, #-0x80]
100035ebc:	ldr	x8, [x8, #0x10]
100035ec0:	str	x25, [x8, x19, lsl #3]
100035ec4:	b	0x100035dc4
100035ec8:	cmp	w22, #0x3b
100035ecc:	b.eq	0x100035ef0
100035ed0:	cmp	w22, #0x3c
100035ed4:	b.ne	0x100035f04
100035ed8:	fcmp	d2, #0.0
100035edc:	b.eq	0x100035f04
100035ee0:	fdiv	d0, d1, d2
100035ee4:	b	0x100035ef4
100035ee8:	fadd	d0, d1, d2
100035eec:	b	0x100035ef4
100035ef0:	fmul	d0, d1, d2
100035ef4:	str	d0, [sp, #0x90]
100035ef8:	ldr	d0, [sp, #0x90]
100035efc:	fcmp	d0, d0
100035f00:	fcsel	d0, d0, d8, vc
100035f04:	ldur	x8, [x29, #-0x80]
100035f08:	ldr	x8, [x8, #0x10]
100035f0c:	str	d0, [x8, x19, lsl #3]
100035f10:	b	0x100035dc4
100035f14:	mul	x8, x9, x8
100035f18:	b	0x100035db8
100035f1c:	sdiv	x8, x8, x9
100035f20:	b	0x100035db8
100035f24:	mov	x8, #0x0
100035f28:	b	0x100035db8
100035f2c:	ldr	d0, [sp, #0xe0]
100035f30:	ldr	d1, [sp, #0xc0]
100035f34:	fadd	d0, d0, d1
100035f38:	b	0x100035f48
100035f3c:	ldr	d0, [sp, #0xe0]
100035f40:	ldr	d1, [sp, #0xc0]
100035f44:	fmul	d0, d0, d1
100035f48:	stur	d0, [x29, #-0x90]
100035f4c:	ldur	d0, [x29, #-0x90]
100035f50:	fcmp	d0, d0
100035f54:	mov	x8, #0x7ff8000000000000
100035f58:	fmov	d1, x8
100035f5c:	fcsel	d0, d0, d1, vc
100035f60:	ldr	x8, [sp, #0x68]
100035f64:	bl	_create_float
100035f68:	b	0x100034dd0
100035f6c:	fmul	d1, d2, d3
100035f70:	stur	d1, [x29, #-0x90]
100035f74:	ldur	d1, [x29, #-0x90]
100035f78:	fcmp	d1, d1
100035f7c:	fcsel	d1, d1, d0, vc
100035f80:	ldr	x11, [sp, #0x68]
100035f84:	ldr	x11, [x11, #0x10]
100035f88:	ldr	x11, [x11, #0x10]
100035f8c:	str	d1, [x11, x9]
100035f90:	add	x9, x9, #0x8
100035f94:	cmp	x10, x9
100035f98:	b.eq	0x100034dd0
100035f9c:	ldr	d2, [sp, #0xe0]
100035fa0:	ldr	d3, [x8, x9]
100035fa4:	movi.2d	v1, #0000000000000000
100035fa8:	cmp	w22, #0x3a
100035fac:	b.gt	0x100035fc8
100035fb0:	cmp	w22, #0x39
100035fb4:	b.eq	0x100035fe8
100035fb8:	cmp	w22, #0x3a
100035fbc:	b.ne	0x100035f80
100035fc0:	fsub	d1, d2, d3
100035fc4:	b	0x100035f70
100035fc8:	cmp	w22, #0x3b
100035fcc:	b.eq	0x100035f6c
100035fd0:	cmp	w22, #0x3c
100035fd4:	b.ne	0x100035f80
100035fd8:	fcmp	d3, #0.0
100035fdc:	b.eq	0x100035f80
100035fe0:	fdiv	d1, d2, d3
100035fe4:	b	0x100035f70
100035fe8:	fadd	d1, d2, d3
100035fec:	b	0x100035f70
100035ff0:	sdiv	x10, x9, x8
100035ff4:	msub	x0, x10, x8, x9
100035ff8:	b	0x1000353d0
100035ffc:	cmp	w8, #0x1
100036000:	b.ne	0x100036178
100036004:	cmp	w9, #0x1
100036008:	b.ne	0x100036178
10003600c:	ldr	w2, [x19, #0x4]
100036010:	ldr	x0, [sp, #0x68]
100036014:	mov	w1, #0x1
100036018:	mov	x3, x2
10003601c:	bl	_eval_create_array
100036020:	ldr	w10, [x19, #0x4]
100036024:	cmp	w10, #0x1
100036028:	b.lt	0x100034dd0
10003602c:	mov	x9, #0x0
100036030:	ldr	x8, [x19, #0x10]
100036034:	lsl	x10, x10, #3
100036038:	mov	x11, #0x7ff8000000000000
10003603c:	fmov	d0, x11
100036040:	b	0x100036074
100036044:	fmul	d1, d2, d3
100036048:	stur	d1, [x29, #-0x90]
10003604c:	ldur	d1, [x29, #-0x90]
100036050:	fcmp	d1, d1
100036054:	fcsel	d1, d1, d0, vc
100036058:	ldr	x11, [sp, #0x68]
10003605c:	ldr	x11, [x11, #0x10]
100036060:	ldr	x11, [x11, #0x10]
100036064:	str	d1, [x11, x9]
100036068:	add	x9, x9, #0x8
10003606c:	cmp	x10, x9
100036070:	b.eq	0x100034dd0
100036074:	ldr	d2, [x8, x9]
100036078:	ldr	d3, [sp, #0xc0]
10003607c:	movi.2d	v1, #0000000000000000
100036080:	cmp	w22, #0x3a
100036084:	b.gt	0x1000360a0
100036088:	cmp	w22, #0x39
10003608c:	b.eq	0x1000360c0
100036090:	cmp	w22, #0x3a
100036094:	b.ne	0x100036058
100036098:	fsub	d1, d2, d3
10003609c:	b	0x100036048
1000360a0:	cmp	w22, #0x3b
1000360a4:	b.eq	0x100036044
1000360a8:	cmp	w22, #0x3c
1000360ac:	b.ne	0x100036058
1000360b0:	fcmp	d3, #0.0
1000360b4:	b.eq	0x100036058
1000360b8:	fdiv	d1, d2, d3
1000360bc:	b	0x100036048
1000360c0:	fadd	d1, d2, d3
1000360c4:	b	0x100036048
1000360c8:	ldp	q0, q1, [x29, #-0x90]
1000360cc:	ldr	x8, [sp, #0x68]
1000360d0:	stp	q0, q1, [x8]
1000360d4:	b	0x100034dd0
1000360d8:	mov	x22, #0x0
1000360dc:	ldr	x21, [sp, #0xc0]
1000360e0:	cbz	x21, 0x1000360f0
1000360e4:	mov	x0, x21
1000360e8:	bl	0x1002ba5c8 ; symbol stub for: _strlen
1000360ec:	b	0x1000360f4
1000360f0:	mov	x0, #0x0
1000360f4:	add	x19, x0, x22
1000360f8:	add	x0, x19, #0x1
1000360fc:	bl	0x1002ba130 ; symbol stub for: _malloc
100036100:	cbz	x0, 0x100036134
100036104:	mov	x22, x0
100036108:	add	x2, x19, #0x1
10003610c:	mov	x1, x20
100036110:	bl	_safe_strncpy
100036114:	add	x2, x19, #0x1
100036118:	mov	x1, x21
10003611c:	bl	_safe_strncat
100036120:	strb	wzr, [x0, x19]
100036124:	ldr	x0, [sp, #0x68]
100036128:	mov	x1, x22
10003612c:	bl	_eval_create_string
100036130:	b	0x100034158
100036134:	adrp	x8, 837 ; 0x10037b000
100036138:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
10003613c:	ldr	x0, [x8]
100036140:	adrp	x1, 651 ; 0x1002c1000
100036144:	add	x1, x1, #0xf72 ; literal pool for: "Error: Memory allocation failed in string concatenation\n"
100036148:	bl	_safe_fprintf
10003614c:	b	0x100034660
100036150:	adrp	x8, 837 ; 0x10037b000
100036154:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100036158:	ldr	x3, [x8]
10003615c:	adrp	x0, 651 ; 0x1002c1000
100036160:	add	x0, x0, #0xeeb ; literal pool for: "Error: Type mismatch in scalar-array operator\n"
100036164:	mov	w1, #0x2e
100036168:	mov	w2, #0x1
10003616c:	bl	0x1002ba04c ; symbol stub for: _fwrite
100036170:	mov	x8, x19
100036174:	b	0x100034dcc
100036178:	cmp	w9, #0x3
10003617c:	b.ne	0x100036390
100036180:	cmp	w8, #0x3
100036184:	b.ne	0x100036390
100036188:	cmp	w22, #0x39
10003618c:	b.ne	0x100036a30
100036190:	ldr	w2, [x19, #0x4]
100036194:	ldr	x28, [sp, #0x68]
100036198:	mov	x0, x28
10003619c:	mov	w1, #0x3
1000361a0:	mov	x3, x2
1000361a4:	bl	_eval_create_array
1000361a8:	ldr	w8, [x19, #0x4]
1000361ac:	cmp	w8, #0x1
1000361b0:	b.lt	0x100034dd0
1000361b4:	mov	x25, #0x0
1000361b8:	ldr	x19, [x19, #0x10]
1000361bc:	lsl	x26, x8, #3
1000361c0:	ldr	x20, [x19, x25]
1000361c4:	ldr	x21, [sp, #0xc0]
1000361c8:	mov	x0, x20
1000361cc:	bl	0x1002ba5c8 ; symbol stub for: _strlen
1000361d0:	mov	x22, x0
1000361d4:	mov	x0, x21
1000361d8:	bl	0x1002ba5c8 ; symbol stub for: _strlen
1000361dc:	mov	x23, x0
1000361e0:	add	x27, x0, x22
1000361e4:	add	x0, x27, #0x1
1000361e8:	bl	0x1002ba130 ; symbol stub for: _malloc
1000361ec:	mov	x24, x0
1000361f0:	mov	x1, x20
1000361f4:	mov	x2, x22
1000361f8:	bl	0x1002ba154 ; symbol stub for: _memcpy
1000361fc:	add	x0, x24, x22
100036200:	mov	x1, x21
100036204:	mov	x2, x23
100036208:	bl	0x1002ba154 ; symbol stub for: _memcpy
10003620c:	strb	wzr, [x24, x27]
100036210:	ldr	x8, [x28, #0x10]
100036214:	ldr	x8, [x8, #0x10]
100036218:	str	x24, [x8, x25]
10003621c:	add	x25, x25, #0x8
100036220:	cmp	x26, x25
100036224:	b.ne	0x1000361c0
100036228:	b	0x100034dd0
10003622c:	ldr	w2, [x19, #0x4]
100036230:	ldr	x0, [sp, #0x68]
100036234:	mov	w1, #0x0
100036238:	mov	x3, x2
10003623c:	bl	_eval_create_array
100036240:	ldr	w10, [x19, #0x4]
100036244:	cmp	w10, #0x1
100036248:	b.lt	0x100034dd0
10003624c:	mov	x9, #0x0
100036250:	ldr	x8, [x19, #0x10]
100036254:	lsl	x10, x10, #3
100036258:	b	0x100036290
10003625c:	add	x13, x12, x11
100036260:	sub	x11, x11, x12
100036264:	cmp	w22, #0x3a
100036268:	csel	x11, x11, xzr, eq
10003626c:	cmp	w22, #0x39
100036270:	csel	x11, x13, x11, eq
100036274:	ldr	x12, [sp, #0x68]
100036278:	ldr	x12, [x12, #0x10]
10003627c:	ldr	x12, [x12, #0x10]
100036280:	str	x11, [x12, x9]
100036284:	add	x9, x9, #0x8
100036288:	cmp	x10, x9
10003628c:	b.eq	0x100034dd0
100036290:	ldr	x11, [sp, #0xe0]
100036294:	ldr	x12, [x8, x9]
100036298:	cmp	w22, #0x3a
10003629c:	b.le	0x10003625c
1000362a0:	cmp	w22, #0x3b
1000362a4:	b.eq	0x1000362c4
1000362a8:	cmp	w22, #0x3c
1000362ac:	b.eq	0x1000362cc
1000362b0:	cmp	w22, #0x3d
1000362b4:	b.ne	0x1000362d4
1000362b8:	sdiv	x13, x11, x12
1000362bc:	msub	x11, x13, x12, x11
1000362c0:	b	0x100036274
1000362c4:	mul	x11, x12, x11
1000362c8:	b	0x100036274
1000362cc:	sdiv	x11, x11, x12
1000362d0:	b	0x100036274
1000362d4:	mov	x11, #0x0
1000362d8:	b	0x100036274
1000362dc:	cmp	w8, #0x3
1000362e0:	b.ne	0x100036390
1000362e4:	cmp	w9, #0x3
1000362e8:	b.ne	0x100036390
1000362ec:	cmp	w22, #0x39
1000362f0:	b.ne	0x100036a30
1000362f4:	ldr	w2, [x19, #0x4]
1000362f8:	ldr	x28, [sp, #0x68]
1000362fc:	mov	x0, x28
100036300:	mov	w1, #0x3
100036304:	mov	x3, x2
100036308:	bl	_eval_create_array
10003630c:	ldr	w8, [x19, #0x4]
100036310:	cmp	w8, #0x1
100036314:	b.lt	0x100034dd0
100036318:	mov	x25, #0x0
10003631c:	ldr	x19, [x19, #0x10]
100036320:	lsl	x26, x8, #3
100036324:	ldr	x20, [sp, #0xe0]
100036328:	ldr	x21, [x19, x25]
10003632c:	mov	x0, x20
100036330:	bl	0x1002ba5c8 ; symbol stub for: _strlen
100036334:	mov	x22, x0
100036338:	mov	x0, x21
10003633c:	bl	0x1002ba5c8 ; symbol stub for: _strlen
100036340:	mov	x23, x0
100036344:	add	x27, x0, x22
100036348:	add	x0, x27, #0x1
10003634c:	bl	0x1002ba130 ; symbol stub for: _malloc
100036350:	mov	x24, x0
100036354:	mov	x1, x20
100036358:	mov	x2, x22
10003635c:	bl	0x1002ba154 ; symbol stub for: _memcpy
100036360:	add	x0, x24, x22
100036364:	mov	x1, x21
100036368:	mov	x2, x23
10003636c:	bl	0x1002ba154 ; symbol stub for: _memcpy
100036370:	strb	wzr, [x24, x27]
100036374:	ldr	x8, [x28, #0x10]
100036378:	ldr	x8, [x8, #0x10]
10003637c:	str	x24, [x8, x25]
100036380:	add	x25, x25, #0x8
100036384:	cmp	x26, x25
100036388:	b.ne	0x100036324
10003638c:	b	0x100034dd0
100036390:	ldr	x28, [sp, #0x68]
100036394:	and	w8, w22, #0xfffffffe
100036398:	cmp	w8, #0x3e
10003639c:	b.ne	0x100036410
1000363a0:	cmp	w23, #0x2
1000363a4:	b.ne	0x100036488
1000363a8:	ldr	x8, [x21, #0x58]
1000363ac:	ldr	x1, [x8]
1000363b0:	add	x0, sp, #0xd0
1000363b4:	mov	x2, x20
1000363b8:	mov	x3, #0x0
1000363bc:	bl	_eval_expression_with_record_origin
1000363c0:	ldrb	w8, [sp, #0xd4]
1000363c4:	cmp	w8, #0x1
1000363c8:	b.eq	0x100033b44
1000363cc:	ldr	x8, [x21, #0x58]
1000363d0:	ldr	x1, [x8, #0x8]
1000363d4:	add	x0, sp, #0xb0
1000363d8:	mov	x2, x20
1000363dc:	mov	x3, #0x0
1000363e0:	bl	_eval_expression_with_record_origin
1000363e4:	ldrb	w8, [sp, #0xb4]
1000363e8:	ldr	w21, [sp, #0xd0]
1000363ec:	cmp	w8, #0x1
1000363f0:	b.ne	0x100036520
1000363f4:	cmp	w21, #0x9
1000363f8:	b.ne	0x1000347a4
1000363fc:	ldp	x0, x20, [sp, #0xe0]
100036400:	bl	0x1002ba004 ; symbol stub for: _free
100036404:	mov	x0, x20
100036408:	bl	_free_function_signature
10003640c:	b	0x1000347a4
100036410:	cmp	w8, #0x44
100036414:	b.ne	0x1000364a4
100036418:	cmp	w23, #0x2
10003641c:	b.ne	0x100036504
100036420:	ldr	x8, [x21, #0x58]
100036424:	ldr	x1, [x8]
100036428:	add	x0, sp, #0xd0
10003642c:	mov	x2, x20
100036430:	mov	x3, #0x0
100036434:	bl	_eval_expression_with_record_origin
100036438:	ldrb	w8, [sp, #0xd4]
10003643c:	tbnz	w8, #0x0, 0x100033b44
100036440:	ldrb	w8, [sp, #0xd5]
100036444:	tbnz	w8, #0x0, 0x100033b44
100036448:	ldrb	w8, [sp, #0xd6]
10003644c:	tbnz	w8, #0x0, 0x100033b44
100036450:	ldr	w9, [sp, #0xd0]
100036454:	ldr	x8, [sp, #0xe0]
100036458:	cmp	w22, #0x44
10003645c:	b.ne	0x1000365ac
100036460:	cmp	w9, #0x1
100036464:	b.le	0x100036628
100036468:	cmp	w9, #0xe
10003646c:	b.eq	0x1000366c4
100036470:	cmp	w9, #0xc
100036474:	b.eq	0x10003663c
100036478:	cmp	w9, #0x2
10003647c:	b.ne	0x1000366c8
100036480:	tbz	w8, #0x0, 0x10003663c
100036484:	b	0x1000366c8
100036488:	adrp	x8, 837 ; 0x10037b000
10003648c:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100036490:	ldr	x3, [x8]
100036494:	adrp	x0, 652 ; 0x1002c2000
100036498:	add	x0, x0, #0x4 ; literal pool for: "Error: Equality operators require 2 arguments\n"
10003649c:	mov	w1, #0x2e
1000364a0:	b	0x100034310
1000364a4:	cmp	w22, #0x46
1000364a8:	b.ne	0x100034dc8
1000364ac:	cmp	w23, #0x1
1000364b0:	b.ne	0x100036590
1000364b4:	ldr	x8, [x21, #0x58]
1000364b8:	ldr	x1, [x8]
1000364bc:	add	x0, sp, #0xd0
1000364c0:	mov	x2, x20
1000364c4:	mov	x3, #0x0
1000364c8:	bl	_eval_expression_with_record_origin
1000364cc:	ldrb	w8, [sp, #0xd4]
1000364d0:	cmp	w8, #0x1
1000364d4:	b.eq	0x100033b44
1000364d8:	ldr	w9, [sp, #0xd0]
1000364dc:	ldr	x8, [sp, #0xe0]
1000364e0:	cmp	w9, #0x1
1000364e4:	b.le	0x100036614
1000364e8:	cmp	w9, #0xe
1000364ec:	b.eq	0x1000366b8
1000364f0:	cmp	w9, #0xc
1000364f4:	b.eq	0x100036738
1000364f8:	cmp	w9, #0x2
1000364fc:	b.eq	0x100036744
100036500:	b	0x100036740
100036504:	adrp	x8, 837 ; 0x10037b000
100036508:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
10003650c:	ldr	x3, [x8]
100036510:	adrp	x0, 652 ; 0x1002c2000
100036514:	add	x0, x0, #0x33 ; literal pool for: "Error: Logical operators require 2 arguments\n"
100036518:	mov	w1, #0x2d
10003651c:	b	0x100034310
100036520:	ldr	w20, [sp, #0xb0]
100036524:	cmp	w21, #0xe
100036528:	b.ne	0x100036530
10003652c:	cbz	w20, 0x10003653c
100036530:	cbnz	w21, 0x1000365d4
100036534:	cmp	w20, #0xe
100036538:	b.ne	0x1000365d4
10003653c:	ldr	x8, [sp, #0xe0]
100036540:	ldr	x9, [sp, #0xc0]
100036544:	cmp	x8, x9
100036548:	cset	w23, eq
10003654c:	cmp	w21, #0x9
100036550:	b.ne	0x100036568
100036554:	ldp	x0, x20, [sp, #0xe0]
100036558:	bl	0x1002ba004 ; symbol stub for: _free
10003655c:	mov	x0, x20
100036560:	bl	_free_function_signature
100036564:	ldr	w20, [sp, #0xb0]
100036568:	cmp	w20, #0x9
10003656c:	b.ne	0x100036580
100036570:	ldp	x0, x20, [sp, #0xc0]
100036574:	bl	0x1002ba004 ; symbol stub for: _free
100036578:	mov	x0, x20
10003657c:	bl	_free_function_signature
100036580:	cmp	w22, #0x3e
100036584:	cset	w8, ne
100036588:	eor	w0, w8, w23
10003658c:	b	0x1000367b0
100036590:	adrp	x8, 837 ; 0x10037b000
100036594:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100036598:	ldr	x3, [x8]
10003659c:	adrp	x0, 652 ; 0x1002c2000
1000365a0:	add	x0, x0, #0x61 ; literal pool for: "Error: 'not' requires 1 argument\n"
1000365a4:	mov	w1, #0x21
1000365a8:	b	0x100034310
1000365ac:	cmp	w9, #0x1
1000365b0:	b.le	0x10003664c
1000365b4:	cmp	w9, #0xe
1000365b8:	b.eq	0x100036724
1000365bc:	cmp	w9, #0xc
1000365c0:	b.eq	0x100036660
1000365c4:	cmp	w9, #0x2
1000365c8:	b.ne	0x100036728
1000365cc:	tbz	w8, #0x0, 0x100036660
1000365d0:	b	0x100036728
1000365d4:	mov	x19, x28
1000365d8:	cmp	w21, w20
1000365dc:	b.ne	0x1000368f8
1000365e0:	mov	w23, #0x0
1000365e4:	cmp	w21, #0x3
1000365e8:	b.le	0x100036764
1000365ec:	cmp	w21, #0xb
1000365f0:	b.le	0x1000367e8
1000365f4:	cmp	w21, #0xc
1000365f8:	b.eq	0x100036a0c
1000365fc:	cmp	w21, #0xd
100036600:	b.eq	0x100036a18
100036604:	cmp	w21, #0xe
100036608:	mov	x28, x19
10003660c:	b.eq	0x10003653c
100036610:	b	0x10003654c
100036614:	cbz	w9, 0x1000366b8
100036618:	cmp	w9, #0x1
10003661c:	b.ne	0x100036740
100036620:	tst	x8, #0x7fffffffffffffff
100036624:	b	0x1000366bc
100036628:	cbz	w9, 0x1000366c4
10003662c:	cmp	w9, #0x1
100036630:	b.ne	0x1000366c8
100036634:	tst	x8, #0x7fffffffffffffff
100036638:	b.ne	0x1000366c8
10003663c:	mov	x8, x28
100036640:	mov	w0, #0x0
100036644:	bl	_create_bool
100036648:	b	0x100034dd0
10003664c:	cbz	w9, 0x100036724
100036650:	cmp	w9, #0x1
100036654:	b.ne	0x100036728
100036658:	tst	x8, #0x7fffffffffffffff
10003665c:	b.ne	0x100036728
100036660:	ldr	x8, [x21, #0x58]
100036664:	ldr	x1, [x8, #0x8]
100036668:	add	x0, sp, #0xb0
10003666c:	mov	x2, x20
100036670:	mov	x3, #0x0
100036674:	bl	_eval_expression_with_record_origin
100036678:	ldrb	w8, [sp, #0xb4]
10003667c:	tbnz	w8, #0x0, 0x1000347a4
100036680:	ldrb	w8, [sp, #0xb5]
100036684:	tbnz	w8, #0x0, 0x1000347a4
100036688:	ldrb	w8, [sp, #0xb6]
10003668c:	tbnz	w8, #0x0, 0x1000347a4
100036690:	ldr	w9, [sp, #0xb0]
100036694:	ldr	x8, [sp, #0xc0]
100036698:	cmp	w9, #0x1
10003669c:	b.le	0x100036790
1000366a0:	cmp	w9, #0xe
1000366a4:	b.eq	0x1000367a4
1000366a8:	cmp	w9, #0xc
1000366ac:	b.ne	0x100036718
1000366b0:	mov	w8, #0x0
1000366b4:	b	0x1000367ac
1000366b8:	cmp	x8, #0x0
1000366bc:	cset	w8, ne
1000366c0:	b	0x100036744
1000366c4:	cbz	x8, 0x10003663c
1000366c8:	ldr	x8, [x21, #0x58]
1000366cc:	ldr	x1, [x8, #0x8]
1000366d0:	add	x0, sp, #0xb0
1000366d4:	mov	x2, x20
1000366d8:	mov	x3, #0x0
1000366dc:	bl	_eval_expression_with_record_origin
1000366e0:	ldrb	w8, [sp, #0xb4]
1000366e4:	tbnz	w8, #0x0, 0x1000347a4
1000366e8:	ldrb	w8, [sp, #0xb5]
1000366ec:	tbnz	w8, #0x0, 0x1000347a4
1000366f0:	ldrb	w8, [sp, #0xb6]
1000366f4:	tbnz	w8, #0x0, 0x1000347a4
1000366f8:	ldr	w9, [sp, #0xb0]
1000366fc:	ldr	x8, [sp, #0xc0]
100036700:	cmp	w9, #0x1
100036704:	b.le	0x100036750
100036708:	cmp	w9, #0xe
10003670c:	b.eq	0x1000367a4
100036710:	cmp	w9, #0xc
100036714:	b.eq	0x1000366b0
100036718:	cmp	w9, #0x2
10003671c:	b.eq	0x1000367ac
100036720:	b	0x10003679c
100036724:	cbz	x8, 0x100036660
100036728:	mov	x8, x28
10003672c:	mov	w0, #0x1
100036730:	bl	_create_bool
100036734:	b	0x100034dd0
100036738:	mov	w8, #0x0
10003673c:	b	0x100036744
100036740:	mov	w8, #0x1
100036744:	mov	w9, #0x1
100036748:	bic	w0, w9, w8
10003674c:	b	0x1000367b0
100036750:	cbz	w9, 0x1000367a4
100036754:	cmp	w9, #0x1
100036758:	b.ne	0x10003679c
10003675c:	tst	x8, #0x7fffffffffffffff
100036760:	b	0x1000367a8
100036764:	cmp	w21, #0x1
100036768:	b.gt	0x1000367bc
10003676c:	mov	x28, x19
100036770:	cbz	w21, 0x10003653c
100036774:	cmp	w21, #0x1
100036778:	b.ne	0x10003654c
10003677c:	ldr	d0, [sp, #0xe0]
100036780:	ldr	d1, [sp, #0xc0]
100036784:	fcmp	d0, d1
100036788:	cset	w23, eq
10003678c:	b	0x100036580
100036790:	cbz	w9, 0x1000367a4
100036794:	cmp	w9, #0x1
100036798:	b.eq	0x10003675c
10003679c:	mov	w8, #0x1
1000367a0:	b	0x1000367ac
1000367a4:	cmp	x8, #0x0
1000367a8:	cset	w8, ne
1000367ac:	and	w0, w8, #0x1
1000367b0:	mov	x8, x28
1000367b4:	bl	_create_bool
1000367b8:	b	0x100034dd0
1000367bc:	cmp	w21, #0x2
1000367c0:	b.eq	0x100036904
1000367c4:	cmp	w21, #0x3
1000367c8:	mov	x28, x19
1000367cc:	b.ne	0x10003654c
1000367d0:	ldr	x0, [sp, #0xe0]
1000367d4:	ldr	x1, [sp, #0xc0]
1000367d8:	bl	0x1002ba58c ; symbol stub for: _strcmp
1000367dc:	cmp	w0, #0x0
1000367e0:	cset	w23, eq
1000367e4:	b	0x100036580
1000367e8:	cmp	w21, #0x4
1000367ec:	b.eq	0x100036914
1000367f0:	cmp	w21, #0x6
1000367f4:	mov	x28, x19
1000367f8:	b.ne	0x10003654c
1000367fc:	ldr	x23, [sp, #0xe0]
100036800:	ldr	x24, [sp, #0xc0]
100036804:	ldr	x0, [x23]
100036808:	ldr	x1, [x24]
10003680c:	bl	0x1002ba58c ; symbol stub for: _strcmp
100036810:	cbnz	w0, 0x100036a00
100036814:	ldr	w27, [x23, #0x18]
100036818:	ldr	w8, [x24, #0x18]
10003681c:	cmp	w27, w8
100036820:	b.ne	0x100036a00
100036824:	cmp	w27, #0x1
100036828:	b.lt	0x100036a0c
10003682c:	ldr	x8, [x23, #0x10]
100036830:	ldr	x9, [x24, #0x10]
100036834:	add	x24, x8, #0x10
100036838:	add	x25, x9, #0x10
10003683c:	mov	w26, #0x1
100036840:	ldur	w8, [x24, #-0x10]
100036844:	ldr	x0, [x24]
100036848:	ldur	w9, [x25, #-0x10]
10003684c:	ldr	x1, [x25]
100036850:	cmp	w8, #0xe
100036854:	ccmp	w9, #0x0, #0x0, eq
100036858:	b.eq	0x1000368b8
10003685c:	cmp	w8, #0x0
100036860:	ccmp	w9, #0xe, #0x0, eq
100036864:	b.eq	0x1000368b8
100036868:	cmp	w8, w9
10003686c:	b.ne	0x1000368f8
100036870:	mov	w23, #0x1
100036874:	cmp	w8, #0x1
100036878:	b.le	0x100036898
10003687c:	cmp	w8, #0x2
100036880:	b.eq	0x1000368e0
100036884:	cmp	w8, #0x3
100036888:	b.eq	0x1000368ec
10003688c:	cmp	w8, #0xe
100036890:	b.eq	0x1000368b8
100036894:	b	0x1000368c0
100036898:	cbz	w8, 0x1000368b8
10003689c:	fmov	d0, x0
1000368a0:	fmov	d1, x1
1000368a4:	fcmp	d0, d1
1000368a8:	cset	w9, eq
1000368ac:	cmp	w8, #0x1
1000368b0:	csel	w23, w9, w23, eq
1000368b4:	b	0x1000368c0
1000368b8:	cmp	x0, x1
1000368bc:	cset	w23, eq
1000368c0:	cmp	x26, x27
1000368c4:	b.hs	0x100036a7c
1000368c8:	add	x24, x24, #0x20
1000368cc:	add	x25, x25, #0x20
1000368d0:	add	x26, x26, #0x1
1000368d4:	mov	x28, x19
1000368d8:	tbnz	w23, #0x0, 0x100036840
1000368dc:	b	0x10003654c
1000368e0:	eor	w8, w1, w0
1000368e4:	tst	x8, #0x1
1000368e8:	b	0x1000368bc
1000368ec:	bl	0x1002ba58c ; symbol stub for: _strcmp
1000368f0:	cmp	w0, #0x0
1000368f4:	b	0x1000368bc
1000368f8:	mov	w23, #0x0
1000368fc:	mov	x28, x19
100036900:	b	0x10003654c
100036904:	ldrb	w8, [sp, #0xe0]
100036908:	ldrb	w9, [sp, #0xc0]
10003690c:	cmp	w8, w9
100036910:	b	0x100036a24
100036914:	ldr	x24, [sp, #0xe0]
100036918:	ldr	x8, [sp, #0xc0]
10003691c:	ldr	w25, [x24, #0x4]
100036920:	str	x8, [sp, #0x88]
100036924:	ldr	w8, [x8, #0x4]
100036928:	cmp	w25, w8
10003692c:	b.ne	0x100036a00
100036930:	cmp	w25, #0x1
100036934:	b.lt	0x100036a0c
100036938:	ldr	w26, [x24]
10003693c:	cmp	w26, #0x4
100036940:	b.lo	0x10003694c
100036944:	cmp	w26, #0xe
100036948:	b.ne	0x100036a8c
10003694c:	mov	x27, #0x0
100036950:	cmp	w26, #0x1
100036954:	b.gt	0x100036980
100036958:	cbz	w26, 0x100036990
10003695c:	cmp	w26, #0x1
100036960:	b.ne	0x1000369ac
100036964:	ldr	x8, [x24, #0x10]
100036968:	ldr	d0, [x8, x27, lsl #3]
10003696c:	ldr	x8, [sp, #0x88]
100036970:	ldr	x8, [x8, #0x10]
100036974:	ldr	d1, [x8, x27, lsl #3]
100036978:	fcmp	d0, d1
10003697c:	b	0x1000369e4
100036980:	cmp	w26, #0x2
100036984:	b.eq	0x1000369cc
100036988:	cmp	w26, #0xe
10003698c:	b.ne	0x1000369ac
100036990:	ldr	x8, [x24, #0x10]
100036994:	ldr	x8, [x8, x27, lsl #3]
100036998:	ldr	x9, [sp, #0x88]
10003699c:	ldr	x9, [x9, #0x10]
1000369a0:	ldr	x9, [x9, x27, lsl #3]
1000369a4:	cmp	x8, x9
1000369a8:	b	0x1000369e4
1000369ac:	ldr	x8, [x24, #0x10]
1000369b0:	ldr	x0, [x8, x27, lsl #3]
1000369b4:	ldr	x8, [sp, #0x88]
1000369b8:	ldr	x8, [x8, #0x10]
1000369bc:	ldr	x1, [x8, x27, lsl #3]
1000369c0:	bl	0x1002ba58c ; symbol stub for: _strcmp
1000369c4:	cmp	w0, #0x0
1000369c8:	b	0x1000369e4
1000369cc:	ldr	x8, [x24, #0x10]
1000369d0:	ldrb	w8, [x8, x27]
1000369d4:	ldr	x9, [sp, #0x88]
1000369d8:	ldr	x9, [x9, #0x10]
1000369dc:	ldrb	w9, [x9, x27]
1000369e0:	cmp	w8, w9
1000369e4:	cset	w23, eq
1000369e8:	add	x27, x27, #0x1
1000369ec:	cmp	x27, x25
1000369f0:	b.hs	0x100036a7c
1000369f4:	mov	x28, x19
1000369f8:	tbnz	w23, #0x0, 0x100036950
1000369fc:	b	0x10003654c
100036a00:	mov	w23, #0x0
100036a04:	mov	x28, x19
100036a08:	b	0x100036580
100036a0c:	mov	w23, #0x1
100036a10:	mov	x28, x19
100036a14:	b	0x100036580
100036a18:	ldr	x8, [sp, #0xe0]
100036a1c:	ldr	x9, [sp, #0xc0]
100036a20:	cmp	x8, x9
100036a24:	cset	w23, eq
100036a28:	mov	x28, x19
100036a2c:	b	0x100036580
100036a30:	adrp	x8, 837 ; 0x10037b000
100036a34:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100036a38:	ldr	x3, [x8]
100036a3c:	adrp	x0, 651 ; 0x1002c1000
100036a40:	add	x0, x0, #0xf1a ; literal pool for: "Error: string arrays only support +\n"
100036a44:	mov	w1, #0x24
100036a48:	b	0x100035d78
100036a4c:	adrp	x8, 837 ; 0x10037b000
100036a50:	ldr	x8, [x8, #0x680] ; literal pool symbol address: ___stderrp
100036a54:	ldr	x3, [x8]
100036a58:	adrp	x0, 651 ; 0x1002c1000
100036a5c:	add	x0, x0, #0xf3f ; literal pool for: "Error: unsupported array element type in operator\n"
100036a60:	mov	w1, #0x32
100036a64:	b	0x100035d78
100036a68:	bl	0x1002b9cb0 ; symbol stub for: ___stack_chk_fail
100036a6c:	bl	_eval_expression_impl.cold.3
100036a70:	add	x0, sp, #0xb0
100036a74:	ldr	w1, [sp, #0x88]
100036a78:	bl	_eval_expression_impl.cold.8
100036a7c:	mov	x28, x19
100036a80:	b	0x10003654c
100036a84:	bl	_eval_expression_impl.cold.10
100036a88:	bl	_eval_expression_impl.cold.13
100036a8c:	mov	w23, #0x0
100036a90:	mov	x28, x19
100036a94:	cmp	w20, #0x9
100036a98:	b.eq	0x100036570
100036a9c:	b	0x100036580
100036aa0:	mov	x0, x20
100036aa4:	mov	x1, x24
100036aa8:	bl	_eval_pop_binding_metadata
100036aac:	add	x8, sp, #0xd0
100036ab0:	bl	_create_void
100036ab4:	ldp	q0, q1, [sp, #0xb0]
100036ab8:	stp	q0, q1, [sp, #0x90]
100036abc:	add	x0, sp, #0x90
100036ac0:	add	x2, sp, #0xd0
100036ac4:	ldr	w1, [sp, #0x88]
100036ac8:	bl	_eval_match_release_empty_literal
100036acc:	adrp	x0, 651 ; 0x1002c1000
100036ad0:	add	x0, x0, #0xb39 ; literal pool for: "a checked match guard did not produce bool"
100036ad4:	bl	_eval_match_invariant_failure
100036ad8:	bl	_eval_expression_impl.cold.9
100036adc:	bl	_eval_expression_impl.cold.3
100036ae0:	bl	_eval_expression_impl.cold.12
100036ae4:	bl	_eval_expression_impl.cold.2
100036ae8:	bl	_eval_expression_impl.cold.5
100036aec:	bl	_eval_expression_impl.cold.1
100036af0:	mov	x0, x26
100036af4:	mov	x1, x27
100036af8:	bl	_eval_expression_impl.cold.7
100036afc:	bl	_eval_expression_impl.cold.6
100036b00:	bl	_eval_expression_impl.cold.11
