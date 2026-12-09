"""Read and write MRC volumes in the 1024-byte header layout used by the particle files of the simulated and real data sets.

`READ_mrc(filename)` returns the volume as a numpy array of shape (nz, ny, nx), where (nx, ny, nz) are the first three header
integers; the array is the one `mrcfile` returns. `WRITE_mrc(filename, im)` writes a float32 volume (mode 2) with a header that
stores only the dimensions and the mode.

The header is 56 native-endian 4-byte integers (dimensions in the first three, the mode in the fourth) followed by 10 text lines
of 80 characters. Supported modes: 0 (8-bit signed), 1 (16-bit signed), 2 (32-bit float), 6 (16-bit unsigned).

Was: read_write_mrc.py.
"""
import numpy as np
import struct

def WRITE_mrc(filename, im, num_ints=56, sizeof_int=4, num_chars=800):
    """Write `im` as a float32 volume of shape (nz, ny, nx); the header holds (nx, ny, nz) and the mode."""
    # im = np.swapaxes(im, 0, 2)
    im = np.asarray(im, dtype=np.float32)
    filename = str(filename)
    type_modes = {
        'b': 0,
        'h': 1,
        'f': 2,
        'H': 6
    }
    
    mode = type_modes[im.dtype.char]
    dims = im.shape[::-1]
    header1 = struct.pack('=' + 'l'*num_ints, *(dims + (mode,) + (0,)*(num_ints - len(dims) - 1)))
    header2 = struct.pack('=' + 'c'*num_chars, *(b" ",)*num_chars)
    with open(filename, 'wb') as f:
        f.write(header1)
        f.write(header2)
        f.write(im.tobytes())
    print("Saved")
    
def READ_mrc(filename):
    """Return the volume stored in `filename` as an array of shape (nz, ny, nx); dtype follows the header mode."""
    filename = str(filename)
    input_image = open(filename,'rb')

    num_ints = 56
    sizeof_int = 4
    nlines_header = 10
    num_chars = 80
    head1 = input_image.read(num_ints*sizeof_int) # read 56 long ints
    head2 = input_image.read(nlines_header*num_chars) #read 10 lines of 80 chars
    byte_pattern='=' + 'l'*num_ints   #'=' required to get machine independent standard size
    dim = struct.unpack(byte_pattern, head1)[:3][::-1]
    imagetype=struct.unpack(byte_pattern,head1)[3]  #0: 8-bit signed, 1:16-bit signed, 2: 32-bit float, 6: unsigned 16-bit (non-std)
    #print("Imagetype = {}".format(imagetype ))
    if (imagetype == 0):
        imtype='b'
    elif (imagetype ==1):
        imtype='h'
    elif (imagetype ==2):
        imtype='f4'
    elif (imagetype ==6):
        imtype='H'
    else:
        type='unknown'   #should put a fail here

    num_voxels = dim[0]*dim[1]*dim[2]
    image_data = np.fromfile(file=input_image,dtype=imtype,count=num_voxels).reshape(dim)
    input_image.close()
    return image_data