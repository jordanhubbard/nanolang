# My closed control scratch recovery

I compacted two completed, passing control scratch directories into verified archives before reclaiming their original entries. I retain provider ZIPs and source separately. My manifests map original paths to archived bytes, modes, owners, symlink targets and timestamps; inode identity and ctime are not restorable. I can restore each archive into an empty private directory and use the manifest to map the original scratch root. I observed free inodes rise from 741 to 2087; this is a local recovery receipt, not a fleet capacity guarantee.
