// Pickle protocol 2 reading VM for PyTorch .pt files (pt_io.go holds the
// container and torch semantics). Opcode bytes were pinned against real
// torch.save fixtures (torch 2.4.0, protocols 2 and 5) and CPython
// pickle.py, not from memory; opcodes outside the table fail with
// ErrPTUnsupported instead of misparsing.
package gotorch

import (
	bin "encoding/binary"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// ptGlobal is a resolved pickle GLOBAL/STACK_GLOBAL reference (module+name).
type ptGlobal struct {
	Module, Name string
}

// ptPendingTensor defers tensor construction in the legacy format, where
// storage bytes trail the pickles and are only addressable after the
// storage-key list has been read (see ptLoadLegacy).
type ptPendingTensor struct {
	st             *ptStorage
	offset         int64
	sizes, strides []int
	requiresGrad   bool
}

// ptUnpickler executes one pickle stream.
type ptUnpickler struct {
	buf   []byte
	pos   int
	memo  map[int]any
	stack []any
	marks []int
	pers  func(pid any) (any, error)
}

func (u *ptUnpickler) read(n int) ([]byte, error) {
	if len(u.buf)-u.pos < n {
		return nil, fmt.Errorf("%w: truncated pickle at %d (need %d bytes)", ErrPTFormat, u.pos, n)
	}
	p := u.buf[u.pos : u.pos+n]
	u.pos += n
	return p, nil
}

func (u *ptUnpickler) readByte() (byte, error) {
	b, err := u.read(1)
	if err != nil {
		return 0, err
	}
	return b[0], nil
}

// readLine reads a '\n'-terminated line (without the newline).
func (u *ptUnpickler) readLine() (string, error) {
	for i := u.pos; ; i++ {
		if i >= len(u.buf) {
			return "", fmt.Errorf("%w: unterminated pickle string", ErrPTFormat)
		}
		if u.buf[i] == '\n' {
			s := string(u.buf[u.pos:i])
			u.pos = i + 1
			return s, nil
		}
	}
}

func (u *ptUnpickler) push(v any) { u.stack = append(u.stack, v) }

func (u *ptUnpickler) pop() (any, error) {
	if len(u.stack) == 0 {
		return nil, fmt.Errorf("%w: pickle stack underflow", ErrPTFormat)
	}
	v := u.stack[len(u.stack)-1]
	u.stack = u.stack[:len(u.stack)-1]
	return v, nil
}

func (u *ptUnpickler) peek() any { return u.stack[len(u.stack)-1] }

// popMark pops items back to the innermost MARK (pickle mark-object
// protocol). The items are copied: the stack may keep growing while the
// tuple is alive, and re-appending into the shared array would corrupt the
// tuple's own first element (self-reference).
func (u *ptUnpickler) popMark() ([]any, error) {
	if len(u.marks) == 0 || u.marks[len(u.marks)-1] > len(u.stack) {
		return nil, fmt.Errorf("%w: MARK stack corrupt", ErrPTFormat)
	}
	m := u.marks[len(u.marks)-1]
	u.marks = u.marks[:len(u.marks)-1]
	items := make([]any, len(u.stack)-m)
	copy(items, u.stack[m:])
	u.stack = u.stack[:m]
	return items, nil
}

// readIntLen reads a signed little-endian integer of at most 8 bytes.
// Longer LONG1/LONG4 payloads only occur in the legacy format's random
// file-magic id, whose value no consumer reads: it is skipped as 0.
func (u *ptUnpickler) readIntLen(nlen byte) (int64, error) {
	n, err := u.readByte()
	if err != nil {
		return 0, err
	}
	if n > 8 {
		if int(n) > len(u.buf)-u.pos {
			return 0, fmt.Errorf("%w: truncated pickle integer", ErrPTFormat)
		}
		u.pos += int(n)
		return 0, nil
	}
	b, err := u.read(int(n))
	if err != nil {
		return 0, err
	}
	var v uint64
	for i, c := range b {
		v |= uint64(c) << (8 * i)
	}
	return int64(v), nil
}

// readLen reads a length prefix of 1, 4 or 8 bytes (LE) and checks it
// against the remaining buffer (guards huge-allocation opcodes).
func (u *ptUnpickler) readLen(n int) (int, error) {
	var v uint64
	switch n {
	case 1:
		b, err := u.readByte()
		if err != nil {
			return 0, err
		}
		v = uint64(b)
	case 4:
		b, err := u.read(4)
		if err != nil {
			return 0, err
		}
		v = uint64(bin.LittleEndian.Uint32(b))
	default: // 8
		b, err := u.read(8)
		if err != nil {
			return 0, err
		}
		v = bin.LittleEndian.Uint64(b)
	}
	if v > uint64(len(u.buf)-u.pos) {
		return 0, fmt.Errorf("%w: pickle string length %d exceeds stream", ErrPTFormat, v)
	}
	return int(v), nil
}

// dictPut stores a key/value pair into a pickled dict, rejecting non-string
// keys (torch containers only carry string keys at rest).
func dictPut(m map[string]any, k, v any) error {
	ks, ok := k.(string)
	if !ok {
		return fmt.Errorf("%w: dict key of type %T is not a string", ErrPTUnsupported, k)
	}
	m[ks] = v
	return nil
}

// pairsToMap builds a map from a list of [key, value] pairs (OrderedDict
// REDUCE with a non-empty argument).
func pairsToMap(args []any) (any, error) {
	m := map[string]any{}
	if len(args) == 0 {
		return m, nil
	}
	items, ok := args[0].([]any)
	if !ok {
		return nil, fmt.Errorf("%w: bad OrderedDict argument %T", ErrPTFormat, args[0])
	}
	for _, it := range items {
		pair, ok := it.([]any)
		if !ok || len(pair) != 2 {
			return nil, fmt.Errorf("%w: bad OrderedDict item %v", ErrPTFormat, it)
		}
		if err := dictPut(m, pair[0], pair[1]); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// reduce applies a callable previously pushed by GLOBAL/STACK_GLOBAL.
func (u *ptUnpickler) reduce(g ptGlobal, args []any) (any, error) {
	switch g.Module + "." + g.Name {
	case "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_tensor":
		return ptRebuildTensor(args)
	case "torch._utils._rebuild_tensor_v3":
		// v3 = v2 + trailing dtype tag; the storage already carries dtype.
		if len(args) < 4 {
			return nil, fmt.Errorf("%w: _rebuild_tensor_v3 wants >=4 args, got %d", ErrPTFormat, len(args))
		}
		return ptRebuildTensor(args[:min(len(args), 6)])
	case "collections.OrderedDict":
		return pairsToMap(args)
	default:
		return nil, fmt.Errorf("%w: unsupported pickle global %s.%s", ErrPTUnsupported, g.Module, g.Name)
	}
}

// build applies BUILD (obj.__setstate__ semantics); tensors ignore it (the
// backward-hooks OrderedDict is already a REDUCE argument), maps merge.
func ptBuild(obj, state any) (any, error) {
	switch o := obj.(type) {
	case map[string]any:
		m, ok := state.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("%w: BUILD state %T on dict", ErrPTUnsupported, state)
		}
		for k, v := range m {
			if err := dictPut(o, k, v); err != nil {
				return nil, err
			}
		}
		return o, nil
	case *Tensor[float32], *Tensor[float64], *Tensor[int64], *Tensor[bool], *ptPendingTensor:
		return obj, nil
	}
	return nil, fmt.Errorf("%w: BUILD on %T", ErrPTUnsupported, obj)
}

// newobj handles NEWOBJ; torch containers do not use it (only REDUCE), so
// every class here is unsupported.
func ptNewObj(g ptGlobal, args []any) (any, error) {
	return nil, fmt.Errorf("%w: unsupported pickle NEWOBJ for %s.%s", ErrPTUnsupported, g.Module, g.Name)
}

// run executes the stream until STOP and returns the top of stack.
func (u *ptUnpickler) run() (any, error) {
	if u.memo == nil {
		u.memo = map[int]any{}
	}
	for {
		op, err := u.readByte()
		if err != nil {
			return nil, err
		}
		switch op {
		case 0x80: // PROTO: version byte, ignore
			if _, err := u.read(1); err != nil {
				return nil, err
			}
		case 0x95: // FRAME: 8-byte frame length, ignore
			if _, err := u.read(8); err != nil {
				return nil, err
			}
		case 0x2e: // STOP
			return u.pop()
		case 0x30: // POP
			if _, err := u.pop(); err != nil {
				return nil, err
			}
		case 0x31: // POP_MARK
			if _, err := u.popMark(); err != nil {
				return nil, err
			}
		case 0x4e: // NONE
			u.push(nil)
		case 0x88: // NEWTRUE
			u.push(true)
		case 0x89: // NEWFALSE
			u.push(false)
		case 0x4b, 0x4d, 0x4a, 0x4c, 0x8a, 0x8b: // ints
			var v int64
			switch op {
			case 0x4b: // BININT1
				b, err := u.readByte()
				if err != nil {
					return nil, err
				}
				v = int64(b)
			case 0x4d: // BININT2
				b, err := u.read(2)
				if err != nil {
					return nil, err
				}
				v = int64(bin.LittleEndian.Uint16(b))
			case 0x4a: // BININT (int32)
				b, err := u.read(4)
				if err != nil {
					return nil, err
				}
				v = int64(int32(bin.LittleEndian.Uint32(b)))
			case 0x4c: // LONG: decimal line with trailing 'L'
				line, err := u.readLine()
				if err != nil {
					return nil, err
				}
				line = strings.TrimSuffix(line, "L")
				if v, err = strconv.ParseInt(line, 10, 64); err != nil {
					return nil, fmt.Errorf("%w: bad LONG %q: %v", ErrPTFormat, line, err)
				}
			default: // LONG1 / LONG4
				nlen := byte(1)
				if op == 0x8b {
					nlen = 4
				}
				if v, err = u.readIntLen(nlen); err != nil {
					return nil, err
				}
			}
			u.push(v)
		case 0x47: // BINFLOAT: big-endian float64
			b, err := u.read(8)
			if err != nil {
				return nil, err
			}
			u.push(math.Float64frombits(bin.BigEndian.Uint64(b)))
		case 0x46, 0x49: // FLOAT / INT: ASCII line
			line, err := u.readLine()
			if err != nil {
				return nil, err
			}
			if op == 0x49 { // INT: legacy 01/00 booleans
				if line == "01" {
					u.push(true)
					continue
				}
				if line == "00" {
					u.push(false)
					continue
				}
			}
			if op == 0x46 {
				var f float64
				if _, err := fmt.Sscanf(line, "%g", &f); err != nil {
					return nil, fmt.Errorf("%w: bad FLOAT %q", ErrPTFormat, line)
				}
				u.push(f)
				continue
			}
			v, err := strconv.ParseInt(line, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("%w: bad INT %q", ErrPTFormat, line)
			}
			u.push(v)
		case 0x58, 0x8c, 0x8d: // BINUNICODE / SHORT_BINUNICODE / BINUNICODE8
			var n int
			switch op {
			case 0x58:
				n, err = u.readLen(4)
			case 0x8c:
				n, err = u.readLen(1)
			default:
				n, err = u.readLen(8)
			}
			if err != nil {
				return nil, err
			}
			b, err := u.read(n)
			if err != nil {
				return nil, err
			}
			u.push(string(b))
		case 0x42, 0x43, 0x8e, 0x96: // BINBYTES / SHORT_BINBYTES / BINBYTES8 / BYTEARRAY8
			var n int
			switch op {
			case 0x42:
				n, err = u.readLen(4)
			case 0x43:
				n, err = u.readLen(1)
			default:
				n, err = u.readLen(8)
			}
			if err != nil {
				return nil, err
			}
			b, err := u.read(n)
			if err != nil {
				return nil, err
			}
			cp := make([]byte, n)
			copy(cp, b)
			u.push(cp)
		case 0x5d: // EMPTY_LIST
			u.push([]any{})
		case 0x61: // APPEND
			v, err := u.pop()
			if err != nil {
				return nil, err
			}
			l, ok := u.peek().([]any)
			if !ok {
				return nil, fmt.Errorf("%w: APPEND on %T", ErrPTFormat, u.peek())
			}
			u.stack[len(u.stack)-1] = append(l, v)
		case 0x65: // APPENDS
			items, err := u.popMark()
			if err != nil {
				return nil, err
			}
			l, ok := u.peek().([]any)
			if !ok {
				return nil, fmt.Errorf("%w: APPENDS on %T", ErrPTFormat, u.peek())
			}
			u.stack[len(u.stack)-1] = append(l, items...)
		case 0x7d: // EMPTY_DICT
			u.push(map[string]any{})
		case 0x64: // DICT (4-byte item count, informational)
			if _, err := u.read(4); err != nil {
				return nil, err
			}
			items, err := u.popMark()
			if err != nil {
				return nil, err
			}
			if len(items)%2 != 0 {
				return nil, fmt.Errorf("%w: DICT with odd item count", ErrPTFormat)
			}
			m := map[string]any{}
			for i := 0; i < len(items); i += 2 {
				if err := dictPut(m, items[i], items[i+1]); err != nil {
					return nil, err
				}
			}
			u.push(m)
		case 0x73: // SETITEM
			v, err := u.pop()
			if err != nil {
				return nil, err
			}
			k, err := u.pop()
			if err != nil {
				return nil, err
			}
			m, ok := u.peek().(map[string]any)
			if !ok {
				return nil, fmt.Errorf("%w: SETITEM on %T", ErrPTFormat, u.peek())
			}
			if err := dictPut(m, k, v); err != nil {
				return nil, err
			}
		case 0x75: // SETITEMS
			items, err := u.popMark()
			if err != nil {
				return nil, err
			}
			if len(items)%2 != 0 {
				return nil, fmt.Errorf("%w: SETITEMS with odd item count", ErrPTFormat)
			}
			m, ok := u.peek().(map[string]any)
			if !ok {
				return nil, fmt.Errorf("%w: SETITEMS on %T", ErrPTFormat, u.peek())
			}
			for i := 0; i < len(items); i += 2 {
				if err := dictPut(m, items[i], items[i+1]); err != nil {
					return nil, err
				}
			}
		case 0x29: // EMPTY_TUPLE
			u.push([]any{})
		case 0x74: // TUPLE (to MARK)
			items, err := u.popMark()
			if err != nil {
				return nil, err
			}
			u.push(items)
		case 0x85, 0x86, 0x87: // TUPLE1/2/3
			n := int(op - 0x85 + 1)
			items := make([]any, n)
			for i := n - 1; i >= 0; i-- {
				v, err := u.pop()
				if err != nil {
					return nil, err
				}
				items[i] = v
			}
			u.push(items)
		case 0x8f, 0x91: // EMPTY_SET / FROZENSET (read as list)
			if op == 0x91 {
				items, err := u.popMark()
				if err != nil {
					return nil, err
				}
				u.push(items)
			} else {
				u.push([]any{})
			}
		case 0x28: // MARK
			u.marks = append(u.marks, len(u.stack))
		case 0x52: // REDUCE
			args, err := u.pop()
			if err != nil {
				return nil, err
			}
			gv, err := u.pop()
			if err != nil {
				return nil, err
			}
			g, ok := gv.(ptGlobal)
			if !ok {
				return nil, fmt.Errorf("%w: REDUCE on %T", ErrPTFormat, gv)
			}
			al, ok := args.([]any)
			if !ok {
				return nil, fmt.Errorf("%w: REDUCE args %T", ErrPTFormat, args)
			}
			v, err := u.reduce(g, al)
			if err != nil {
				return nil, err
			}
			u.push(v)
		case 0x62: // BUILD
			state, err := u.pop()
			if err != nil {
				return nil, err
			}
			obj, err := u.pop()
			if err != nil {
				return nil, err
			}
			v, err := ptBuild(obj, state)
			if err != nil {
				return nil, err
			}
			u.push(v)
		case 0x81: // NEWOBJ
			args, err := u.pop()
			if err != nil {
				return nil, err
			}
			gv, err := u.pop()
			if err != nil {
				return nil, err
			}
			g, ok := gv.(ptGlobal)
			if !ok {
				return nil, fmt.Errorf("%w: NEWOBJ on %T", ErrPTFormat, gv)
			}
			al, ok := args.([]any)
			if !ok {
				return nil, fmt.Errorf("%w: NEWOBJ args %T", ErrPTFormat, args)
			}
			v, err := ptNewObj(g, al)
			if err != nil {
				return nil, err
			}
			u.push(v)
		case 0x63: // GLOBAL: two '\n'-terminated lines
			mod, err := u.readLine()
			if err != nil {
				return nil, err
			}
			name, err := u.readLine()
			if err != nil {
				return nil, err
			}
			u.push(ptGlobal{Module: mod, Name: name})
		case 0x93: // STACK_GLOBAL
			nv, err := u.pop()
			if err != nil {
				return nil, err
			}
			mv, err := u.pop()
			if err != nil {
				return nil, err
			}
			name, ok := nv.(string)
			if !ok {
				return nil, fmt.Errorf("%w: STACK_GLOBAL name %T", ErrPTFormat, nv)
			}
			mod, ok := mv.(string)
			if !ok {
				return nil, fmt.Errorf("%w: STACK_GLOBAL module %T", ErrPTFormat, mv)
			}
			u.push(ptGlobal{Module: mod, Name: name})
		case 0x50: // PERSID (legacy string persistent id)
			pid, err := u.readLine()
			if err != nil {
				return nil, err
			}
			if u.pers == nil {
				return nil, fmt.Errorf("%w: PERSID without persistent_load", ErrPTFormat)
			}
			v, err := u.pers(pid)
			if err != nil {
				return nil, err
			}
			u.push(v)
		case 0x51: // BINPERSID
			args, err := u.pop()
			if err != nil {
				return nil, err
			}
			if u.pers == nil {
				return nil, fmt.Errorf("%w: BINPERSID without persistent_load", ErrPTFormat)
			}
			v, err := u.pers(args)
			if err != nil {
				return nil, err
			}
			u.push(v)
		case 0x71, 0x72: // BINPUT / LONG_BINPUT
			var idx int
			if op == 0x71 {
				b, err := u.readByte()
				if err != nil {
					return nil, err
				}
				idx = int(b)
			} else {
				n, err := u.read(4)
				if err != nil {
					return nil, err
				}
				idx = int(bin.LittleEndian.Uint32(n))
			}
			u.memo[idx] = u.peek()
		case 0x68, 0x6a: // BINGET / LONG_BINGET
			var idx int
			if op == 0x68 {
				b, err := u.readByte()
				if err != nil {
					return nil, err
				}
				idx = int(b)
			} else {
				n, err := u.read(4)
				if err != nil {
					return nil, err
				}
				idx = int(bin.LittleEndian.Uint32(n))
			}
			v, ok := u.memo[idx]
			if !ok {
				return nil, fmt.Errorf("%w: memo %d not found", ErrPTFormat, idx)
			}
			u.push(v)
		case 0x94: // MEMOIZE
			u.memo[len(u.memo)] = u.peek()
		default:
			return nil, fmt.Errorf("%w: unsupported pickle opcode 0x%02x at %d", ErrPTUnsupported, op, u.pos-1)
		}
	}
}
