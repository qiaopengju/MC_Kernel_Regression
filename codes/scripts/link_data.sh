# # link
# ls /ssd0/qpj/dataset/tungsten_scene/results/ | \
#     xargs -I {} ln -s /ssd0/qpj/dataset/tungsten_scene/results/{} data/train/{}

# ls /ssd0/qpj/dataset/NeuralJS-dataset/ | \
#     xargs -I {} ln -s /ssd0/qpj/dataset/NeuralJS-dataset/{} data/test/{}

spp_list=("0032" "0064" "0128" "0256" "0512" "1024" "2048" "4096" "8192" "65536")
# spp_list=("0128" "0256" "0512" "1024" "65536")

workspace=`pwd`
cd /data/qpj/data/ssd2_data/
pwd
for spp in ${spp_list[@]}
do
    cat $workspace/data/scene.txt | xargs -I {} ls {}-${spp}spp.exr | \
        xargs -I {} ln -s /data/qpj/data/ssd2_data/{} $workspace/data/train/{}
done
cd $workspace

# delete 2-16 spp 4096, 8192spp
# rm data/train/*-2spp.exr data/train/*-4spp.exr data/train/*-8spp.exr data/train/*-16spp.exr data/train/*-4096spp.exr data/train/*-8192spp.exr
# rm data/train/*-0002spp.exr data/train/*-0004spp.exr data/train/*-0008spp.exr data/train/*-0016spp.exr