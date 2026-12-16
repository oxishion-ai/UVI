"""Compose C8's code literal codec with actual incremental parse and VM admission."""
from shion_native.cycle7_decode import AdmittingConstraint, search_admitted_plan
from shion_native.cycle8_literals import bind_code, restore_string_slots


class BoundTextConstraint(AdmittingConstraint):
    def __init__(self,nums,strings,budget):
        super().__init__(nums,max_executions=budget)
        self.strings=dict(strings)

    def _restore(self,text):
        return restore_string_slots(super()._restore(text),self.strings)


def _prepare(prompt,budget,numbers):
    value, nums, strings=bind_code(prompt,numbers=numbers)
    return value,BoundTextConstraint(nums,strings,budget)


def search_grounded_plan(model,prompt,**kwargs):
    return search_admitted_plan(model,prompt,prepare_plan=_prepare,**kwargs)
