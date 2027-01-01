# SPDX-FileCopyrightText: 2026 SeisSol Group
#
# SPDX-License-Identifier: MIT
"""Defects of what a body says of itself, and of the check that asks."""

from .edits import sub
from .files import (ABSTR, BUILD, CORE, EMIT, ENGINES, FORWARD, GEN, OPTIONS,
                    PASSES, PASS_MANAGER, PIPE, ROLES, SYM, WRAP)

GROUPS = {}

#: What the verifier takes for a fault, and the claims it holds together.
GROUPS['claims'] = ('tests/pir/test_claims.py', [
    ('what stands in a pair of braces unknown behind it',
     sub(PASSES, '                if _braces(s):\n', '                if False:\n', 1)),
    ('known behind every block',
     sub(PASSES, '                if _braces(s):\n', '                if s.op == Op.RAWBLOCK:\n', 1)),
    ('a pair of braces that some lanes do not enter',
     sub(PASSES, '        if s.op != Op.RAWBLOCK or s.text:\n', '        if True:\n', 1)),
    ('a head that nobody reads entered by all',
     sub(PASSES, '        if s.op != Op.RAWBLOCK or s.text:\n', '        if s.op != Op.RAWBLOCK:\n', 1)),
    ('a flag that is no number',
     sub(PASSES, "                for t in (result, type_)) and type_.base == Datatype.BOOL)\n",
         "                for t in (result, type_)) and False)\n", 1)),
    ('any number for any other',
     sub(PASSES, "                for t in (result, type_)) and type_.base == Datatype.BOOL)\n",
         "                for t in (result, type_)))\n", 1)),
    ('a number for a flag',
     sub(PASSES, "                for t in (result, type_)) and type_.base == Datatype.BOOL)\n",
         "                for t in (result, type_))\n"
         "            and Datatype.BOOL in (result.base, type_.base))\n", 1)),
    ('a scalar as wide as its own type',
     sub(ENGINES, "    if elem is not None and getattr(type_, 'length', None) is not None:\n",
         '    if elem is not None:\n', 1)),
    ('a lane held to others that are not there',
     sub(PASSES, '            if (lanes != 1 and t.layout is not None\n',
         '            if (t.layout is not None\n', 1)),
    ('a broadcast as wrong as a read',
     sub(PASSES, "    if s.op == Op.RELAYOUT or s.attr('crosslane') or s.attr('alike'):\n",
         "    if s.op == Op.RELAYOUT or s.attr('alike'):\n", 1)),
    ('what is made of a broadcast as wrong',
     sub(PASSES, '    return bool(own) and all(v.layout is not None\n',
         '    return False and all(v.layout is not None\n', 1)),
    ('no claim held to the values it is made of',
     sub(PASSES, '    return bool(own) and all(v.layout is not None\n',
         '    return bool(own) or all(v.layout is not None\n', 1)),
    ('a text that reads the lane said to be one number',
     sub(BUILD, '            and uniform <= Uniformity.LANE < _join(args)):\n',
         '            and False):\n', 1)),
    ('a read that a lane moves said to be one number',
     sub(SYM, '        and any(isinstance(x, Value) and x.uniformity <= Uniformity.LANE\n'
                 '                for x in moved)):\n', '        and False):\n', 1)),
    ('registers that claim nothing',
     sub(BUILD, '        if (align is None and space is MemSpace.REGISTER\n',
         '        if (False and space is MemSpace.REGISTER\n', 1)),
    ('memory that claims what nobody proved',
     sub(BUILD, '        if (align is None and space is MemSpace.REGISTER\n',
         '        if (align is None\n', 1)),
    ('what a pass points at registers claiming nothing',
     sub(ENGINES, "    if getattr(getattr(value, 'type', None), 'length', None) is not None:\n"
                  "        kept += (('align', RELAXED),)\n", '', 1)),
    ('a message held to what a cast needs',
     sub(PASSES, "                if s.attr('engine') is not None:\n",
         "                if False:\n", 1)),
])

#: The waits of a loop whose copies are issued a trip ahead.
GROUPS['waitedbehind'] = ('tests/pir/test_claims.py', [
    ('copies waited for in the trip waited for behind the loop',
     sub(WRAP, "            if not (isinstance(a, Value) and isinstance(a.type, TokenType)\n"
               "                    and a.id not in self.left)),\n",
         "            ),\n", 1)),
    ('nothing waited for behind the loop',
     sub(WRAP, "            self.left[a.id] if isinstance(a, Value) and a.id in self.left\n"
               "            else a for a in self.wait.args\n"
               "            if not (isinstance(a, Value) and isinstance(a.type, TokenType)\n"
               "                    and a.id not in self.left)),\n",
         "            a for a in self.wait.args if not isinstance(a, Value)),\n", 1)),
    ('a wait for the last of its transfers alone',
     sub(WRAP, '            wait = retired.setdefault(id(p.wait), _Retired(p.wait))\n',
         '            wait = retired[id(p.wait)] = _Retired(p.wait)\n', 1)),
    ('the first trip\'s copy waited for in every trip',
     sub(WRAP, '            self.held.get(a.id, a) if isinstance(a, Value) else a\n',
         '            a\n', 1)),
    ('a window of the loop named behind it',
     sub(WRAP, '            accesses = tuple(replace(a, base=window)\n',
         '            accesses = tuple(a\n', 1)),
])

#: How far the threads are said to agree on a value, where it is made, where a
#: loop closes and where the verifier asks.
GROUPS['agreement'] = ('tests/pir/test_agreement.py', [
    ('a branch that decides nothing',
     sub(BUILD, '                       _join([self.cond] + [r.yielded[i]\n'
                '                                            for r in (self._then, self._else)\n'
                '                                            if i < len(r.yielded)]),\n',
         '                       _join([r.yielded[i]\n'
         '                                            for r in (self._then, self._else)\n'
         '                                            if i < len(r.yielded)]),\n', 1)),
    ('a branch that hands on what everybody has',
     sub(BUILD, '                       _join([self.cond] + [r.yielded[i]\n'
                '                                            for r in (self._then, self._else)\n'
                '                                            if i < len(r.yielded)]),\n',
         '                       _join([self.cond]),\n', 1)),
    ("an element's address everybody's",
     sub(BUILD, '                       uniform=_stated(uniform, _join(args), hint))\n',
         '                       uniform=_stated(uniform, Uniformity.GRID, hint))\n', 1)),
    ("an element's number everybody's",
     sub(BUILD, '        level = _join((bound, *at))\n', '        level = _join(at)\n', 1)),
    ('a declaration that says nothing of what is known',
     sub(BUILD, '                       uniform=_own(layout) if uniform is None else uniform)\n',
         '                       uniform=Uniformity.LANE if uniform is None else uniform)\n', 1)),
    ("what a text reads of registers everybody's",
     sub(BUILD, '                       uniform=min(self._read_alike(base, space, args, layout),\n'
                '                                   _own(layout)))\n',
         '                       uniform=_join(args))\n', 1)),
    ('the block\'s memory a multiplication\'s',
     sub(BUILD, '                     if arena == GeneralLexicon.TOTAL_SHR_MEM\n',
         '                     if False\n', 1)),
    ("a multiplication's memory the block's",
     sub(BUILD, '                     if arena == GeneralLexicon.TOTAL_SHR_MEM\n',
         '                     if True\n', 1)),
    ('what a lane has instead asked of nobody',
     sub(BUILD, '            beside = ((predicate, other)\n'
                '                      if other is not None or unstored else ())\n',
         '            beside = ()\n', 1)),
    ('a lane that has nothing asked what',
     sub(BUILD, '                      if other is not None or unstored else ())\n',
         '                      if predicate is not None else ())\n', 1)),
    ("half of a number everybody's",
     sub(BUILD, '        vs = tuple(self.value(t, hint=h, uniform=_join(args))\n',
         '        vs = tuple(self.value(t, hint=h)\n', 1)),
    ('what a loop carries as it started',
     sub(BUILD, '            settle(loop)\n', '            pass\n', 1)),
    ('what goes round a loop the same for all lanes',
     sub(BUILD, '                          uniform=min(self._carried, _join((init,))),\n',
         '                          uniform=_join((init,)),\n', 1)),
    ('what a loop leaves the same for all lanes',
     sub(BUILD, "            self.builder.value(t, hint=f'res{i}', "
                'uniform=self._carried,\n',
         "            self.builder.value(t, hint=f'res{i}',\n", 1)),
    ('what a branch leaves the same for all lanes',
     sub(BUILD, "            self.builder.value(t, hint=f'sel{i}', "
                'uniform=self._agreed(i),\n',
         "            self.builder.value(t, hint=f'sel{i}',\n", 1)),
    ('settled in one walk',
     sub(PASSES, '                changed.add(v.id)\n                moved = True\n',
         '                changed.add(v.id)\n', 1)),
    ('what is made of it left as it was',
     sub(PASSES, '    while moved:\n        moved = False\n        for s in walk_stmts((loop,)):\n',
         '    while moved:\n        moved = False\n        for s in (loop,):\n', 1)),
    ('a sum that goes apart a number for all lanes',
     sub(PASSES, "                object.__setattr__(v, 'layout', less[1])\n", '', 1)),
    ('the number that a trip hands on for that of every lane',
     sub(BUILD, '                    layout.is_distributed or lanes_agree(arg)):\n',
         '                    True):\n', 1)),
    ('lanes that leave when they like with one sum',
     sub(PASSES, "        made += [('result', t, at + (lo, hi, step))\n",
         "        made += [('result', t, at)\n", 1)),
    ('nobody asked for the claims',
     sub(PASSES, '        if v.uniformity > held:\n', '        if False:\n', 1)),
    ('one step too much is none',
     sub(PASSES, '        if v.uniformity > held:\n', '        if v.uniformity > held + 1:\n', 1)),
    ('the counter not asked',
     sub(PASSES, "        made.append(('counter', counter, (lo, step)))\n", '', 1)),
    ('nor what is written in place',
     sub(PASSES, '            for v in written_in_place(s):\n', '            for v in ():\n', 1)),
    ('a call that leaves the same with all asked what it is handed',
     sub(PASSES, "                of = () if s.attr('alike') else s.args\n",
         "                of = s.args\n", 1)),
    ('and who comes to it not asked',
     sub(PASSES, "                of = () if s.attr('alike') else s.args\n",
         "                if s.attr('alike'):\n"
         "                    continue\n"
         "                of = s.args\n", 1)),
    ('nor who comes there',
     sub(PASSES, '                if reached < declared.get(v.id, Uniformity.GRID):\n',
         '                if False:\n', 1)),
    ('who comes there held against who is all',
     sub(PASSES, '                if reached < declared.get(v.id, Uniformity.GRID):\n',
         '                if True:\n', 1)),
    ('a fold taken for what it folds',
     sub(PASSES, "            s.op in (Op.RELAYOUT, Op.ALLOC) or s.attr('alike')\n",
         "            s.op in (Op.RELAYOUT, Op.ALLOC)\n", 1)),
    ('what stands in registers read off its index',
     sub(PASSES, "            or _broadcasts(s) or _of_the_lane(s)):\n",
         "            or _broadcasts(s)):\n", 1)),
    ('the lanes agree where the block has to',
     sub(CORE, '    return not isinstance(x, Value) or x.uniformity >= Uniformity.MULT\n',
         '    return not isinstance(x, Value) or x.uniformity >= Uniformity.BLOCK\n', 1)),
    ("the first element the multiplication's, in a block of one",
     sub(GEN, '                                uniform=(Uniformity.MULT if loop is None\n'
              '                                         else loop.index_uniformity()),\n',
         '                                uniform=Uniformity.MULT,\n', 1)),
])

#: A load that becomes what the lane holds itself, and what was said of it.
GROUPS['ownreads'] = ('tests/pir/test_forward.py tests/pir/test_agreement.py', [
    ('a register said to be what stood in memory',
     sub(FORWARD, '        if lanes_agree(said) and not self._alike(s):\n', '        if False:\n', 1)),
    ('one that all filled alike as well each lane its own',
     sub(FORWARD, '        if lanes_agree(said) and not self._alike(s):\n', '        if lanes_agree(said):\n', 1)),
    ('a value said to be what stood in memory',
     sub(FORWARD, '        return lower_claims(body, self.own, less) if less or self.own else body\n',
         '        return lower_claims(body, self.own) if self.own else body\n', 1)),
    ('alike where some of the lanes were left out',
     sub(FORWARD, '            return not lanes & ~flow.insts[store].mask and bool(put) and (\n',
         '            return bool(put) and (\n', 1)),
    ('a copy of registers each lane its own',
     sub(FORWARD, '                or filled(lanes, put))\n', '                or False)\n', 1)),
    ('a copy of registers alike',
     sub(FORWARD, '                or filled(lanes, put))\n', '                or True)\n', 1)),
    ('what is made of it in one walk',
     sub(PASSES, '                    moved.add(v.id)\n                    again = True\n',
         '                    moved.add(v.id)\n', 1)),
    ('what is made of it left as it was said to be',
     sub(PASSES, '                    moved.add(v.id)\n                    again = True\n',
         '                    again = True\n', 1)),
    ('what a loop carries read under its old name',
     sub(PASSES, '                    regions=tuple(replace(r, args=tuple(map(named, r.args)),\n',
         '                    regions=tuple(replace(r, args=r.args,\n', 1)),
    ('the flag read under its old name',
     sub(PASSES, '                    predicate=named(s.predicate),\n',
         '                    predicate=s.predicate,\n', 1)),
    ('the address read under its old name',
     sub(PASSES, '                    args=tuple(map(named, s.args)),\n', '', 1)),
])

#: Where a finding is an error.
GROUPS['irverify'] = ('tests/pir/test_claims.py', [
    ('a body that nobody looks at as it is built',
     sub(PASS_MANAGER, "        if self._verify != 'off':\n", "        if False:\n", 1)),
    ('looked at where nobody asked',
     sub(PASS_MANAGER, "        if self._verify != 'off':\n", "        if True:\n", 1)),
    ('nor behind the passes',
     sub(PASS_MANAGER, "            if self._verify == 'passes':\n", "            if False:\n", 1)),
    ('behind every pass under `ends`',
     sub(PASS_MANAGER, "            if self._verify == 'passes':\n",
         "            if self._verify != 'off':\n                assert self._verify == 'passes'\n", 1)),
    ('no word of the pass',
     sub(PIPE, "               else f'{self.where} after {stage}', self.lanes)\n",
         "               else self.where, self.lanes)\n", 1)),
    ('a finding that a build on trial keeps to itself',
     sub(CORE, 'class BrokenRule(BaseException):\n', 'class BrokenRule(Exception):\n', 1)),
    ('the body that is emitted unseen',
     sub(ABSTR, "      pir.insist(body, 'shared body as emitted', num_threads)\n",
         "      pass\n", 1)),
    ('the lanes of a multiplication not told',
     sub(ABSTR, "                        where='shared body', lanes=lanes,\n",
         "                        where='shared body',\n", 1)),
    ('the word for it part of the kernel',
     sub(OPTIONS, "        env='TF_IR_VERIFY',\n        parse=parse_ir_verify,\n        codegen=False,\n",
         "        env='TF_IR_VERIFY',\n        parse=parse_ir_verify,\n", 1)),
    ('any word taken',
     sub(OPTIONS, "  if value not in ('off', 'ends', 'passes'):\n", "  if False:\n", 1)),
])

#: What joins the body only once all of it is built.
GROUPS['unfinished'] = ('tests/pir/test_unfinished_branches.py', [
    ('half a branch forgotten where its scope ends',
     sub(BUILD, '            self._check_whole(scope)\n', '            pass\n',
         1)),
    ('forgotten where the body ends',
     sub(BUILD, '        self._check_whole(self._stack[0])\n', '', 1)),
    ('no second arm waited for',
     sub(BUILD, "        self.builder.waits(self, 'its second arm')\n", '',
         1)),
    ('nor a second role',
     sub(BUILD, "        self.builder.waits(self, f'the role {self.roles[1]."
                "name}')\n", '', 1)),
    ('nor the last of several',
     sub(ROLES, "f'the role {missing[0].name}' if missing else None", 'None',
         1)),
    ('a whole branch waited for',
     sub(BUILD, '        self.builder.waits(self, None)\n        self._finish'
                '()\n', '        self._finish()\n', 1)),
    ('a second arm ahead of the first',
     sub(BUILD, '        if self._then is None:\n', '        if False:\n',
         1)),
    ('a second role ahead of the first',
     sub(BUILD, '        if self._regions[0] is None:\n', '        if False:'
                '\n', 1)),
    ('half a branch left by an attempt that is given up',
     sub(BUILD, '        scope.waiting = waiting\n', '', 1)),
    ('one that waits around the attempt gone with it',
     sub(BUILD, '        waiting = dict(scope.waiting)\n',
         '        waiting = {}\n', 1)),
    ('told in place of the error that was on its way',
     sub(BUILD, '        region = self.builder.pop(check=exc_type is None)\n'
                '        if exc_type is not None:\n            return False\n'
                '        self.builder.emit(Stmt(op=Op.IF, args=(self.cond,), '
                'regions=(region,),\n',
         '        region = self.builder.pop()\n'
         '        if exc_type is not None:\n            return False\n'
         '        self.builder.emit(Stmt(op=Op.IF, args=(self.cond,), '
         'regions=(region,),\n', 1)),
    ('an access to no buffer written as one',
     sub(EMIT, '        if base is None:\n            raise IRError(\'an acces'
               's to no buffer',
         '        if False:\n            raise IRError(\'an access to no '
         'buffer', 1)),
])
