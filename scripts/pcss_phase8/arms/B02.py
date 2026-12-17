"""Read back the immutable P8-B02 journal. Does not claim or train a new model."""
from ..close import close


if __name__=='__main__':
    close('B02')
