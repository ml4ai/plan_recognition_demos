"""Prefix-product kata used for unit test scaffolding.

This file is intentionally minimal and independent of the plan-recognition
demos. The solution runs in O(n) time and O(1) extra space (excluding output)
by precomputing left and right prefix products.
"""

from typing import List


class Solution:
    """Compute product of array except self without using division."""

    def productExceptSelf(self, nums: List[int]) -> List[int]:
        """
        Return an array where each position i holds the product of all elements
        except nums[i].

        Args:
            nums: Input list of integers.

        Returns:
            A list of products of length len(nums).
        """
        n = len(nums)
        answer = [1] * n

        # Prefix left products: answer[i] stores product of nums[0..i-1].
        left_product = 1
        for i in range(n):
            answer[i] = left_product
            left_product *= nums[i]

        # Prefix right products: multiply into answer in reverse order.
        right_product = 1
        for i in range(n - 1, -1, -1):
            answer[i] *= right_product
            right_product *= nums[i]

        return answer


def test():
    """Basic regression tests covering positives, zeros, negatives, and edge cases."""
    sol = Solution()

    assert sol.productExceptSelf([1, 2, 3, 4]) == [24, 12, 8, 6]
    assert sol.productExceptSelf([-1, 1, 0, -3, 3]) == [0, 0, 9, 0, 0]
    assert sol.productExceptSelf([2, 3]) == [3, 2]
    assert sol.productExceptSelf([5]) == [1]  # Single element (edge case)
    assert sol.productExceptSelf([0, 0]) == [0, 0]
    assert sol.productExceptSelf([0, 1, 2, 3]) == [6, 0, 0, 0]
    print("All test cases passed!")


if __name__ == "__main__":
    test()
