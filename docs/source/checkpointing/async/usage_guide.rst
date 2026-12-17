Usage guide
===============================================================================
The :py:class:`nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncCallsQueue`
provides application users with an interface to schedule :py:class:`nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncRequest`, 
which defines checkpoint routine, its args/kwargs and finalization steps when the checkpoint routine is finished.
It is recommended to call the `close()` API on the `AsyncCallsQueue` at the end of training to ensure a clean shutdown of the process that manages async checkpointing.
We also extend the API of `abort_nvrx_checkpoint()` to abort the async processes and cleanly restart the `AsyncCallsQueue` in case of any restarts of the training processes.  

:py:class:`nvidia_resiliency_ext.checkpointing.async_ckpt.torch_ckpt.TorchAsyncCheckpoint` 
           is an instatiation of the core utilities to make `torch.save` run asynchronously.

:py:class:`nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver.save_state_dict_async_plan` is an instantiation of the core utilities to make `torch.distributed.save_state_dict` run asynchronously.

The implementation assumes all training ranks creates :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncCallsQueue` and synchronize with :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncCallsQueue.maybe_finalize_async_calls` by default.


Implementation Changes and Evolution
------------------------------------
* We have deprecated our initial implementation of async checkpointing, :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.TemporalAsyncCaller`, using a forked process to run the checkpointing in the background. 

* :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncCallsQueue` is now initialized by default to use :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.PersistentAsyncCaller` instead of :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.TemporalAsyncCaller`.

* :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.PersistentAsyncCaller` spawns a persistent process that runs in a separate CUDA context and writes checkpoint files on threads for intra-node parallelism.

* Now, we don't need :py:func:`~nvidia_resiliency_ext.checkpointing.utils.wrap_for_async` anymore because :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.PersistentAsyncCaller` is safe to call garbage collection in the spawned process.

* :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.PersistentAsyncCaller` runs :py:func:`~nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async.FileSystemWriterAsync.preload_tensors` in the spawned process. 
   So, we've added a new field, :py:attr:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncRequest.preload_fn`, to pass the preload function(preload_fn) to the spawned process.
  
  * The preload_fn should be self-contained with a proper list of arguments with :py:class:`functools.partial`.

  * The preload_fn should be a function that takes a state dictionary and returns a state dictionary.

  * :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.PersistentAsyncCaller` receives GPU tensor IPC handles and prestages them to host memory through a preload_fn 
    so dereference of GPU tensors should be done promptly inside of `preload_fn` if possible.

* A proper termination of the persistent process is required for graceful shutdown.
    
  * Job schedulers(e.g. Slurm, torchrun) should clean up the persistent process and its child workers when the job step is terminated.

  * The following changes will be made in the next release to the implementation of :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.core.PersistentAsyncCaller`:

    * We'll make the persistent process to be terminated when the main process is terminated.

    * Optional child workers created by :py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async.FileSystemWriterAsync` are terminated when the persistent process is terminated.



Synchronization of Asynchronous Checkpoint Requests
---------------------------------------------------
The class :py:class:`nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncCallsQueue`
provides a method to verify whether asynchronous checkpointing has completed in the background.
Each trainer can check the status of its forked checkpoint process by calling
:py:meth:`nvidia_resiliency_ext.checkpointing.async_ckpt.core.AsyncCallsQueue.maybe_finalize_async_calls`
with `blocking=False`.

When a trainer needs to finalize all active checkpoint requests in a blocking manner, it can call the same method with `blocking=True`.

Additionally,
:py:meth:`AsyncCallsQueue.maybe_finalize_async_calls` includes another parameter that must be set to `no_dist=False` when global synchronization across all ranks is required.
For example, if a checkpointing routine needs to write metadata (e.g., iteration or sharding information) after completing a set of checkpoints,
global synchronization ensures that all ranks finish their asynchronous checkpointing before proceeding.

This global synchronization is implemented using a single integer collective operation, ensuring that all ranks have completed their asynchronous checkpoint writes.
The synchronization logic is handled within
:py:meth:`nvidia_resiliency_ext.checkpointing.async_ckpt.core.DistributedAsyncCaller.is_current_async_call_done`, which is invoked by :py:meth:`AsyncCallsQueue.maybe_finalize_async_calls`.

The following snippet demonstrates how global synchronization is performed when `no_dist` is set to `False` (indicating that synchronization is required):

.. code-block:: python

   is_alive = int(self.process.is_alive()) if self.process is not None else 0

   is_done = is_alive
   if not no_dist:
       ten = torch.tensor([is_alive], dtype=torch.int, device=torch.cuda.current_device())



`TorchAsyncCheckpoint` wraps around these synchronization routines in `nvidia_resiliency_ext.checkpointing.async_ckpt.TorchAsyncCheckpoint.finalize_async_save`.
The following example shows how the routine can be used to synchronize the asynchronous checkpoint in a non-blocking / blocking manner

.. code-block:: python

    from nvidia_resiliency_ext.checkpointing.async_ckpt import TorchAsyncCheckpoint
    ...
    async_impl = TorchAsyncCheckpoint

    # Training loop
    while True:
 	async_impl.finalize_async_save(blocking=False)
        # Perform a training iteration
	...
        # Save checkpoint if conditions are met
        if save_condition():
		async_impl.async_save(model.state_dict(), ckpt_dir)

    async_impl.finalize_async_save(blocking=True)


Packing checkpoint writes on POSIX filesystems
---------------------------------------------------

The default ``FileSystemWriterAsync`` uses ordinary file writes. To reduce the
number of small writes, select ``io_mode="packed"``. To request page-cache
bypass and overlap aligned writes within each shard, select ``io_mode="direct"``.
These options change how the worker writes shard bytes. Tensor staging,
serialization, checkpoint metadata and the reader stay the same.

.. code-block:: python

    from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import (
        FileSystemWriterAsync,
    )

    writer = FileSystemWriterAsync(checkpoint_path, io_mode="packed")

    # Alternatively, use up to four outstanding direct writes per shard.
    writer = FileSystemWriterAsync(
        checkpoint_path,
        io_mode="direct",
        io_chunk_size=8 * 1024 * 1024,
        io_depth=4,
    )

``io_chunk_size`` is a positive multiple of the system page size and defaults
to 8 MiB. Packed mode uses a single buffer per open shard. Direct mode uses
``io_depth`` buffers per shard (default four). Depth one issues synchronous
writes inside the async worker. Higher depths add up to ``io_depth`` threads
per open shard. For example, two concurrent direct shards at the defaults
require 64 MiB of packing buffers per rank in addition to the staged tensors.

Each buffer can hold multiple records. Record offsets count logical bytes.
Before the bucket fsync, the worker waits for outstanding writes and writes
the remaining bytes. Direct mode zero-pads the last partial page, then
truncates the file to the exact logical length. A short write or a failed
request fails the save. There is no automatic retry with buffered I/O.

All packed and direct modes require ``os.pwrite`` and are incompatible with ``use_msc=True``
and custom ``open_file`` hooks. Direct mode additionally requires a filesystem
that accepts ``O_DIRECT`` with page-aligned addresses, lengths and offsets.
The filesystem controls actual page-cache behavior. Direct I/O does not
guarantee CPU cache bypass. Measure training step time and save duration
on the target filesystem before choosing a mode or increasing the depth.


Writing staged tensor pages directly
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Select ``io_mode="direct_zero_copy"`` to avoid copying eligible CPU tensor
pages into the packing buffer. This experimental mode requires the same
filesystem support as direct mode, plus ``os.pwritev`` and support for
page-aligned vectored direct writes.

.. code-block:: python

    writer = FileSystemWriterAsync(
        checkpoint_path, io_mode="direct_zero_copy", io_depth=4,
    )

Keep staged CPU tensors immutable until the save finishes. The writer retains
references to the original storage while writes are outstanding. Staging from
GPU to CPU, PyTorch serialization and any configured checksum calculation
still run. The optimization only removes the extra userspace packing copy.

When the serializer exposes a contiguous staged tensor of at least 1 MiB in
one matching buffer, the worker combines its aligned pages with packed ZIP
headers, trailers and unaligned edges. A gap of less than one system page can
precede a tensor archive. DCP metadata points past that gap so the archive
remains readable with the standard PyTorch reader. Use DCP offsets to locate
records rather than adding their sizes. The final partial page is trimmed.

Small tensors, non-contiguous tensors and records without a matching view
within the first 64 KiB of headers use the packed direct path. This can
include transforms or PyTorch versions that materialize a separate buffer.
The packing buffer and thread limits match direct mode. Unsupported or
short vectored writes fail the save. Measure throughput, step time and
checkpoint size on the target filesystem before enabling this mode.


Using Multi-Storage Client with Async Checkpointing
---------------------------------------------------
`nvidia_resiliency_ext` supports saving checkpoints to object stores like AWS S3, Azure Blob Storage, Google Cloud Storage, and more through the NVIDIA Multi-Storage Client (MSC) integration. 

MSC (`GitHub repository <https://github.com/NVIDIA/multi-storage-client>`_) provides a unified API for various storage backends, allowing you to write checkpoints to different storage services using the same code.

Installation
^^^^^^^^^^^^
Install the package with its ``msc`` extra, which installs the Multi-Storage Client:

.. code-block:: bash

    pip install "nvidia-resiliency-ext[msc]"

Each storage backend also needs the matching Multi-Storage Client extra. For AWS S3, for example:

.. code-block:: bash

    pip install "multi-storage-client[boto3]"


Configuration
^^^^^^^^^^^^^

Create a configuration file for the Multi-Storage Client and export the environment variable ``MSC_PROFILE`` to point to it:

.. code-block:: bash

    export MSC_CONFIG=/path/to/your/msc_config.yaml


.. code-block:: yaml
  :caption: Example configuration file used for AWS S3.

  profiles:
    model-checkpoints:
      storage_provider:
        type: s3
        options:
          base_path: bucket-checkpoints # Set the bucket name as the base path
      credentials_provider:
        type: S3Credentials
        options:
          access_key: ${AWS_ACCESS_KEY} # Set the AWS access key in the environment variable
          secret_key: ${AWS_SECRET_KEY} # Set the AWS secret key in the environment variable


Basic Usage
^^^^^^^^^^^

To enable MSC integration, simply pass ``use_msc=True`` when creating the ``FileSystemWriterAsync`` instance.

The MSC URL scheme is ``msc://<profile-name>/<path>``. The example below shows how to save a checkpoint to the ``model-checkpoints`` profile, the data will be stored in the ``bucket-checkpoints`` bucket in AWS S3.

.. code-block:: python

    from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync
   
    # Create writer with MSC enabled
    writer = FileSystemWriterAsync(
        "msc://model-checkpoints/iteration-0010",
        use_msc=True
    )


Example: Saving and Loading Checkpoints with MSC
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following code demonstrates a complete workflow for saving and loading checkpoints using Multi-Storage Client integrations. The :doc:`FileSystemWriter example <examples/writer_example>` also provides an ``enable_msc`` option to use MSC for checkpoint saving and loading.

.. code-block:: python

    import torch
    from torch.distributed.checkpoint import (
        DefaultLoadPlanner,
        DefaultSavePlanner,
        load,
    )

    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncCallsQueue, AsyncRequest
    from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync
    from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
        save_state_dict_async_finalize,
        save_state_dict_async_plan,
    )

    import multistorageclient as msc


    def async_save_checkpoint(checkpoint_path, state_dict, thread_count=2):
        """
        Save checkpoint asynchronously to MSC storage.
        """
        # Create async queue
        async_queue = AsyncCallsQueue()
        
        # Create writer with MSC enabled
        writer = FileSystemWriterAsync(checkpoint_path, thread_count=thread_count, use_msc=True)
        coordinator_rank = 0
        planner = DefaultSavePlanner()
        
        # Plan the save operation
        pending = save_state_dict_async_plan(
            state_dict, writer, None, coordinator_rank, planner=planner
        )
        
        # Create async request with finalization
        save_fn, preload_fn, save_args = writer.get_save_function_and_args()
        
        def finalize_fn():
            """Finalizes async checkpointing and synchronizes processes."""
            save_state_dict_async_finalize(pending)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
        
        async_request = AsyncRequest(save_fn, save_args, [finalize_fn], preload_fn=preload_fn)
        
        # Schedule the request and return the queue for later checking
        async_queue.schedule_async_request(async_request)
        return async_queue


    def load_checkpoint(checkpoint_path, state_dict):
        """
        Load checkpoint from MSC storage into the state_dict.
        """
        # Create reader with MSC path
        reader = msc.torch.MultiStorageFileSystemReader(checkpoint_path, thread_count=2)
        
        # Load the checkpoint into the state_dict
        load(
            state_dict=state_dict,
            storage_reader=reader,
            planner=DefaultLoadPlanner(),
        )
        return state_dict


    # Initialize your model and get state_dict
    model = YourModel()
    state_dict = model.state_dict()

    # Save checkpoint asynchronously
    checkpoint_path = "msc://model-checkpoints/iteration-0010"
    async_queue = async_save_checkpoint(checkpoint_path, state_dict)
    async_queue.maybe_finalize_async_calls(blocking=True, no_dist=False)

    # Load checkpoint synchronously
    loaded_state_dict = load_checkpoint(checkpoint_path, state_dict.copy())


Writing the .metadata File
--------------------------
:py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async.FileSystemWriterAsync`
writes the checkpoint's ``.metadata`` file with its own pickler instead of ``pickle.dump``
(about 16 times faster on large checkpoints). The file is an ordinary
pickle that ``torch.distributed.checkpoint`` loads unchanged. The pickler is used on the PyTorch
versions it was tested with, 2.9 to 2.14; on other versions the file is written with
``pickle.dump``, as PyTorch writes it.

The environment variable ``NVRX_FAST_METADATA_PICKLE``, read once per process, changes this:

* ``0``: write the file with ``pickle.dump``.
* ``python``: use the pure-Python pickler instead of the C++ extension.
* ``force``: use the pickler on untested PyTorch versions too.


Reusing Global Metadata
-----------------------
Building a checkpoint's global metadata gathers every rank's local save plan on the coordinator.
With ``enable_cache=True``,
:py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver.save_state_dict_async_plan`
reuses metadata instead, kept between saves in a
:py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver.CheckpointMetadataCache`
(``metadata_cache``, or the one created by ``init_checkpoint_metadata_cache``):

* After loading a checkpoint, pass its metadata to ``set_cached_global_metadata`` on every rank.
  The first save reuses it if all ranks' local plans write exactly the chunks it lists, checked
  with one ``all_reduce``; otherwise the metadata is built as usual. This needs a planner that
  plans each rank's writes locally (``can_run_decentralized_global_plan``), and no planner data.
* Later saves reuse the previous save's plans and metadata without communicating. The checkpoint
  structure must not change between them: a rank whose local plan changed raises an error.

The cache doesn't modify the metadata passed to ``set_cached_global_metadata``. The caller may
drop its reference to that metadata afterwards, but must not modify it. ``.metadata`` holds only
the fields of torch's ``Metadata``: other attributes a planner sets on the global metadata aren't
written.

``save_state_dict_async_plan`` returns a
:py:class:`~nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver.PendingSave`, to pass
to ``save_state_dict_async_finalize`` as it is. Unpacking it into the three arguments
``save_state_dict_async_finalize`` used to take still works, but is deprecated, and sends every
rank's write results with their fqns as strings.


Best Practices
--------------
* Use process binding to pin the checkpointing process to a specific GPU. This is important for pre-staging tensors to host memory.

.. code-block:: bash

    # Example for a 8 GPU on 2 socket CPU with SLURM
    numactl --cpunodebind=$((SLURM_LOCALID / 4)) --membind=$((SLURM_LOCALID / 4)) python train.py
