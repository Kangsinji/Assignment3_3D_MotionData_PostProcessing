using System;
using System.Collections;
using System.Collections.Generic;
//using System.Diagnostics;
using System.IO;
using System.Text;
using Unity.VisualScripting;
using UnityEditor;
using UnityEditor.Experimental.GraphView;
using UnityEditorInternal;
using UnityEngine;
using UnityEngine.TextCore.Text;
//using System.Diagnostics;

public class BlazeDataExtraction : RealTimeAnimation
{
    public bool b_play = false;
    public int StartFrame = 1;
    // [추가] 재생 구간과 속도
    public int EndFrame = 0;     // 0이면 끝까지 재생
    public int FrameStep = 2;    // 한 번에 넘길 프레임 수 (60fps CSV를 원래 속도로 보려면 2)
    // [추가] 캐릭터 전체를 위아래로 옮겨 발을 바닥에 맞추는 값 (Unity 단위)
    public float y_offset = 0f;
    // [추가] 흰 캡슐 표시 여부 (이 장면에서는 쓰지 않으므로 기본 끔)
    public bool useCapsules = false;
    // [추가] 재생 첫 프레임에서 발이 바닥(floorY)에 닿도록 Y Offset을 자동으로 계산
    public bool autoGround = true;
    // [추가] 데이터 다리 길이와 캐릭터 다리 길이를 비교해 human_scale을 자동으로 계산
    public bool autoScale = true;
    // [추가] 동시 재생용
    public string csvFileName = "";                    // 예: "A_target.csv" (Assets/MotionCSV 폴더 기준). 비우면 기존 폴더 선택 방식
    // [추가] 재생 시작 때 캐릭터(Source Actor)가 씬에 놓인 위치를 저장해 두고, 그 자리에서 움직이게 함
    private Vector3 rootOffset = Vector3.zero;
    public float floorY = 0f;
    private bool needGroundCalib = false;
    // [추가] 매 프레임 발이 바닥보다 내려가면 몸 전체를 들어 올림 (점프로 뜬 것은 그대로 둠)
    public bool preventPenetration = true;
    // [추가] T포즈에서 잰 '발 뼈 위치 ~ 발바닥' 높이. 뼈는 발바닥보다 위에 있어서 이만큼 빼야 실제 발바닥 높이가 됨
    private float soleMargin = 0f;
    public BlazePoseDataFile _BlazeMotionData;
    public Actor Character;

    // joint root cubes
    public Transform jointRoot;
    public float cube_scale = 0.02f;
    public float human_size_scale = 5f;
    public float bone_size = 0.12f;

    public GameObject capsulePrefab;     // 기본 캡슐 프리팹
    [SerializeField] 
    public List<GameObject> capsules = new List<GameObject>();
    public float capsuleRadius = 0.15f;


    private List<GameObject> jointCubes = new List<GameObject>();
    public BlazePoseSkeletonBuilder skel_build_bp;

    // [추가] 발목·발끝 뼈 중 가장 낮은 높이 (매핑이 없으면 float.MaxValue)
    private float LowestFootBoneY(BlazePoseSkeletonBuilder skel_bp)
    {
        float lowest = float.MaxValue;
        foreach (int blaze in new int[] { 27, 28, 31, 32 })
        {
            if (skel_bp.boneMap.ContainsKey(blaze))
                lowest = Mathf.Min(lowest, Character.Bones[skel_bp.boneMap[blaze]].Transform.position.y);
        }
        return lowest;
    }

    // [추가] 재생 시작 (동시 재생 버튼에서도 사용)
    public void StartPlayback()
    {
        warned = false;
        Frame = StartFrame;
        b_play = true;
    }

    // [추가] 같은 경고를 매 프레임 반복하지 않도록
    private bool warned = false;
    private void WarnOnce(string msg)
    {
        if (warned) return;
        warned = true;
        Debug.LogWarning("[BlazeDataExtraction] 캐릭터를 움직이지 못함: " + msg);
    }

    // [추가] 재생 시작 때 본 매핑을 직접 확인하고, 비어 있으면 다시 만든다.
    //  1) Humanoid Animator로 매핑  2) 실패하면 믹사모 뼈 이름("mixamorig:LeftArm" 등)으로 매핑
    private static readonly Dictionary<int, string> mixamoNames = new Dictionary<int, string>
    {
        {0,  "Head"},
        {11, "LeftArm"},      {12, "RightArm"},
        {13, "LeftForeArm"},  {14, "RightForeArm"},
        {15, "LeftHand"},     {16, "RightHand"},
        {23, "LeftUpLeg"},    {24, "RightUpLeg"},
        {25, "LeftLeg"},      {26, "RightLeg"},
        {27, "LeftFoot"},     {28, "RightFoot"},
        {31, "LeftToeBase"},  {32, "RightToeBase"},
    };

    private void EnsureMapping()
    {
        Debug.Log("[BlazeDataExtraction] 재생 시작 (수정 버전 v3)");

        if (Character == null || Character.Bones == null || Character.Bones.Length == 0)
        {
            Debug.LogWarning("[BlazeDataExtraction] Source Actor가 비어 있거나 Actor의 Bones가 없습니다.");
            return;
        }
        // [추가] 캐릭터가 씬에 놓인 위치 (캐릭터 최상위 오브젝트의 Position)
        //  y는 발 높이 자동 맞춤이 따로 처리하므로 x, z만 사용
        Vector3 rootPos = Character.transform.position;
        rootOffset = new Vector3(rootPos.x, 0f, rootPos.z);
        Debug.Log($"[BlazeDataExtraction] {Character.name} 위치에서 재생: x={rootOffset.x:F2}, z={rootOffset.z:F2}");

        if (skel_build_bp == null)
            skel_build_bp = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        if (skel_build_bp.boneMap == null)
            skel_build_bp.boneMap = new Dictionary<int, int>();

        // 1) Humanoid Animator
        if (skel_build_bp.boneMap.Count == 0)
        {
            Animator anim = Character.GetComponentInChildren<Animator>();
            if (anim != null && anim.isHuman)
                skel_build_bp.BuildHumanoidMapping(Character, anim);
            else
                Debug.LogWarning(anim == null
                    ? "[BlazeDataExtraction] Animator를 찾지 못해 믹사모 이름으로 매핑합니다."
                    : "[BlazeDataExtraction] Animator가 Humanoid가 아니라 믹사모 이름으로 매핑합니다.");
        }

        // 2) 믹사모 뼈 이름
        if (skel_build_bp.boneMap.Count == 0)
        {
            foreach (var kv in mixamoNames)
            {
                Actor.Bone found = Array.Find(Character.Bones, b =>
                {
                    string n = b.GetName();
                    return n == kv.Value || n.EndsWith(":" + kv.Value);   // LeftHand와 LeftHandIndex1 구분
                });
                if (found != null) skel_build_bp.boneMap[kv.Key] = found.Index;
            }
        }

        Debug.Log($"[BlazeDataExtraction] 매핑된 관절 수: {skel_build_bp.boneMap.Count} (15개면 정상)");
        if (Character.Bones.Length > 2)
            Debug.Log($"[BlazeDataExtraction] 골반으로 쓰는 본(Bones[2]): {Character.Bones[2].GetName()}");

        // 그래도 비어 있으면, Actor에 들어 있는 뼈 이름을 보여줘서 원인을 찾게 함
        if (skel_build_bp.boneMap.Count == 0)
        {
            List<string> names = new List<string>();
            for (int i = 0; i < Mathf.Min(25, Character.Bones.Length); i++)
                names.Add($"{i}:{Character.Bones[i].GetName()}");
            Debug.LogWarning("[BlazeDataExtraction] 매핑 실패. Actor의 뼈 이름: " + string.Join(", ", names));
        }

        warned = false;
        if (autoScale) AutoComputeScale();
        if (autoGround) { y_offset = 0f; needGroundCalib = true; }
    }

    // [추가] human_scale 자동 계산
    //  골반 위치는 '데이터 좌표 × human_scale'로 정해지고, 다리는 캐릭터 자신의 길이로 그려진다.
    //  두 길이가 맞지 않으면 무릎을 굽힐 때 발이 바닥에 묻히거나 뜬다.
    //  → human_scale = 캐릭터 다리 길이 / 데이터 다리 길이
    private void AutoComputeScale()
    {
        var map = skel_build_bp.boneMap;
        int[] need = { 23, 25, 27, 24, 26, 28 };
        foreach (int idx in need)
            if (!map.ContainsKey(idx)) { Debug.LogWarning("[BlazeDataExtraction] 다리 뼈 매핑이 없어 human_scale 자동 계산을 건너뜁니다."); return; }

        // 캐릭터 다리 길이 (골반→무릎→발목, 왼쪽·오른쪽 평균)
        float CharLeg(int hip, int knee, int ankle)
        {
            Vector3 hipPos = Character.Bones[map[hip]].Transform.position;
            Vector3 kneePos = Character.Bones[map[knee]].Transform.position;
            Vector3 anklePos = Character.Bones[map[ankle]].Transform.position;
            return Vector3.Distance(hipPos, kneePos) + Vector3.Distance(kneePos, anklePos);
        }
        float charLeg = (CharLeg(23, 25, 27) + CharLeg(24, 26, 28)) / 2f;

        // 데이터 다리 길이 (모든 프레임의 중앙값, 미터)
        List<float> lengths = new List<float>();
        foreach (var frame in _BlazeMotionData.frameDict.Values)
        {
            if (frame == null || frame.Count < 33) continue;
            float l = (Vector3.Distance(frame[23], frame[25]) + Vector3.Distance(frame[25], frame[27])
                     + Vector3.Distance(frame[24], frame[26]) + Vector3.Distance(frame[26], frame[28])) / 2f;
            lengths.Add(l);
        }
        if (lengths.Count == 0 || charLeg <= 0f) return;
        lengths.Sort();
        float dataLeg = lengths[lengths.Count / 2];

        human_size_scale = charLeg / dataLeg;
        Debug.Log($"[BlazeDataExtraction] human_scale 자동 계산: {human_size_scale:F3} (캐릭터 다리 {charLeg:F3} / 데이터 다리 {dataLeg:F3}m)");
    }

    // 회전 리타게팅용 캐시
    private Dictionary<int, Quaternion> boneRestRotations = new Dictionary<int, Quaternion>();
    private Dictionary<int, Vector3> boneRestDir = new Dictionary<int, Vector3>(); // 본이 바라보는 기본 방향
    private bool restPoseCaptured = false;

    // Blaze index별로 "어느 자식을 보고 방향을 잡을지" 정의
    // (부모 Blaze → 자식 Blaze)
    private static readonly Dictionary<int, int> directionChildMap = new Dictionary<int, int>
    {
        {11, 13}, // LeftUpperArm  -> LeftElbow
        {13, 15}, // LeftLowerArm  -> LeftWrist
        {12, 14}, // RightUpperArm -> RightElbow
        {14, 16}, // RightLowerArm -> RightWrist
        {23, 25}, // LeftUpperLeg  -> LeftKnee
        {25, 27}, // LeftLowerLeg  -> LeftAnkle
        {24, 26}, // RightUpperLeg -> RightKnee
        {26, 28}, // RightLowerLeg -> RightAnkle
        {27, 31}, // LeftFoot -> LeftToes
        {28, 32}, // RightFoot -> RightToes
    };

    protected override void Setup()
    {
        _BlazeMotionData = ScriptableObject.CreateInstance<BlazePoseDataFile>();
        b_play = false;
        cube_scale = 0.02f;
    }
    protected override void Close()
    {

    }
    
    //feed functions
    Vector3 ConvertBlazeToUnity(Vector3 bp)
    {
        // y축 반전, z축 방향 전환 (필요 시)
        return new Vector3(-bp.x, bp.y, -bp.z);
    }
    public void UpdateCubes(Transform jointRoot, Vector3[] currentPose)
    {
        if (jointRoot == null)
        {
            Debug.LogWarning(" joint_root is null. Please assign it first.");
            return;
        }

        if (currentPose == null || currentPose.Length == 0)
        {
            Debug.LogWarning("currentPose is empty.");
            return;
        }

        // joint_root 아래의 자식들 중 joint_i 이름을 가진 오브젝트를 찾아 업데이트
        for (int i = 0; i < currentPose.Length; i++)
        {
            Transform joint = jointRoot.Find($"joint_{i}");
            if (joint != null)
            {
                Vector3 position_blaze_to_unity = ConvertBlazeToUnity(currentPose[i])*human_size_scale;
                joint.localPosition = position_blaze_to_unity;
                joint.transform.localScale = new Vector3(capsuleRadius, capsuleRadius, capsuleRadius);
            
            }
            else
            {
                Debug.LogWarning($"⚠️ joint_{i} not found under {jointRoot.name}");
            }
        }
    }
    public Quaternion ComputeRotation(Vector3[] worldJointPos)
    {
        // 1. compute forward
        Vector3 leftShoulder = worldJointPos[11];
        Vector3 rightShoulder = worldJointPos[12];
        Vector3 leftHip = worldJointPos[23];
        Vector3 rightHip = worldJointPos[24];
        // 1.1. right vector
        Vector3 right_axis = rightShoulder - leftShoulder;
        right_axis[1] = 0; // horizontal projection of shoulder vector
        right_axis = right_axis.normalized;
        // 1.2. up vector
        Vector3 shoulder_center = (leftShoulder + rightShoulder)/2;
        Vector3 hip_center      = (leftHip + rightHip)/2;
        Vector3 up = (shoulder_center - hip_center).normalized;
        // 1.3. compute forward & orthogonalized up axis
        Vector3 forward_axis = Vector3.Cross(right_axis,up).normalized;
        Vector3 up_axis = Vector3.Cross(forward_axis,right_axis).normalized;

        // 2. compute rotation
        Matrix4x4 rotMatrix = Matrix4x4.identity;
        rotMatrix.SetColumn(0, new Vector4(right_axis.x, right_axis.y, right_axis.z, 0f));     // X axis
        rotMatrix.SetColumn(1, new Vector4(up_axis.x,    up_axis.y,    up_axis.z,    0f));     // Y axis
        rotMatrix.SetColumn(2, new Vector4(forward_axis.x, forward_axis.y, forward_axis.z, 0f)); // Z axis
        rotMatrix.SetColumn(3, new Vector4(0,0,0,1));
        
        return rotMatrix.rotation;
    }
    Vector3 ToPelvisLocal(Vector3 worldJoint, Quaternion pelvisRot, Vector3 pelvisPos)
    {
        // 1) translation 제거
        Vector3 p = worldJoint - pelvisPos;

        // 2) rotation 역변환 적용
        //   world → local 이므로 inverse 회전 적용
        return Quaternion.Inverse(pelvisRot) * p;
    }

    public void ComputeLocalPositions(Vector3[] worldJointPos, out Matrix4x4 origin, out Vector3[] localJointPos)
    {
        int hipL = 23;
        int hipR = 24;
        // pelvis position
        Vector3 hipPos = (worldJointPos[hipL] + worldJointPos[hipR]) * 0.5f;
        // pelvis rotation
        Quaternion hipRot = ComputeRotation(worldJointPos);
        // pelvis world origin
        Matrix4x4 pelvis = Matrix4x4.identity; 
        pelvis.SetTRS(hipPos,hipRot,pelvis.GetScale());
        origin = pelvis;
        // compute local positions
        Vector3[] _localJntPos = new Vector3[worldJointPos.Length];
        for (int i=0; i <worldJointPos.Length; i++)
        {
            _localJntPos[i] = ToPelvisLocal(worldJointPos[i],hipRot,hipPos);
        }
        localJointPos = _localJntPos;

    }
    public void UpdateBlazePose(BlazePoseSkeletonBuilder skel_bp, Vector3[] currentPose)
    {
        // [추가] 캐릭터가 안 움직일 때 원인을 Console에 한 번만 알려줌
        if (currentPose == null || currentPose.Length == 0) { WarnOnce("currentPose가 비어 있습니다. CSV를 다시 불러오세요."); return; }
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0) { WarnOnce("본 매핑(boneMap)이 비어 있습니다. Source Actor 캐릭터에 Humanoid Animator가 있는지 확인하세요."); return; }
        if (Character == null || Character.Bones == null || Character.Bones.Length == 0) { WarnOnce("Source Actor가 비어 있거나 Actor의 Bones가 없습니다."); return; }

        // 첫 프레임에 아직 캡처 안 했으면 T-pose 기준 정보 저장
        if (!restPoseCaptured)
        {
            CaptureRestPose(skel_bp);
        }

        // 1) BlazePose 좌표를 Unity 좌표로 모두 변환
        Vector3[] worldJointPos = new Vector3[currentPose.Length];
        for (int i = 0; i < currentPose.Length; i++)
        {
            worldJointPos[i] = ConvertBlazeToUnity(currentPose[i]) * human_size_scale;
        }

        // 2) compute pelvis origin
        Matrix4x4 pelvis = Matrix4x4.identity;
        Vector3[] local_positions = new Vector3[currentPose.Length];
        ComputeLocalPositions(worldJointPos,out pelvis,out local_positions);
        // [수정] y_offset만큼 위아래로 옮겨서 발이 바닥에 닿도록 조절
        Character.Bones[2].Transform.SetPositionAndRotation(pelvis.GetPosition() + new Vector3(0f, y_offset, 0f) + rootOffset, pelvis.rotation);

        // 3) 각 본의 회전을 방향 벡터 기반으로 갱신
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue;

            if (parentBlaze < 0 || parentBlaze >= worldJointPos.Length) continue;
            if (childBlaze < 0 || childBlaze >= worldJointPos.Length) continue;

            if (!boneRestRotations.ContainsKey(parentBone) ||
                !boneRestDir.ContainsKey(parentBone))
                continue;

            // BlazePose 기준 현재 방향 (부모 -> 자식)
            Vector3 targetDir = worldJointPos[childBlaze] - worldJointPos[parentBlaze];
            if (targetDir.sqrMagnitude < 1e-6f) continue;
            targetDir.Normalize();

            // 캐릭터 기본 포즈에서의 방향 / 회전
            Vector3 restDir = boneRestDir[parentBone];
            Quaternion restRot = boneRestRotations[parentBone];

            // 기본 방향 -> 현재 방향으로 회전 델타 계산
            Quaternion delta = Quaternion.FromToRotation(pelvis.rotation * restDir, targetDir);
            
            // 최종 회전 = 델타 * 기본 회전
            Character.Bones[parentBone].Transform.rotation = delta * pelvis.rotation * restRot;
        }

        // [수정] 발바닥 높이 = 발 뼈 높이 - soleMargin
        float sole = LowestFootBoneY(skel_bp) - soleMargin;

        // 재생 첫 프레임: 발바닥을 floorY에 맞추는 Y Offset 계산 (이후 프레임에도 같은 값 사용)
        if (needGroundCalib)
        {
            needGroundCalib = false;
            if (sole < float.MaxValue / 2)
            {
                float delta = floorY - sole;
                y_offset += delta;
                Character.Bones[2].Transform.position += new Vector3(0f, delta, 0f);
                sole += delta;
                Debug.Log($"[BlazeDataExtraction] 발을 바닥에 맞춤: Y Offset = {y_offset:F3}");
            }
        }

        // [추가] 매 프레임: 발바닥이 바닥보다 아래면 그 깊이만큼 몸 전체를 들어 올림
        //  (바닥보다 위에 있는 프레임 = 점프 중인 프레임은 그대로 둠)
        if (preventPenetration && sole < floorY)
        {
            Character.Bones[2].Transform.position += new Vector3(0f, floorY - sole, 0f);
        }
    }


    public void DrawBlazeSkel(BlazePoseSkeletonBuilder skel_bp, float boneSize, Color boneColor)
    {
        // 1. boneMap이 없거나 비어있으면 바로 리턴
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] boneMap is not initialized — skipping draw.");
            return;
        }

        // 2. blazePoseBones도 체크
        if (skel_bp.blazePoseBones == null || skel_bp.blazePoseBones.GetLength(0) == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] blazePoseBones is not defined — skipping draw.");
            return;
        }

        UltiDraw.Begin();

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= Character.Bones.Length) continue;
            if (child < 0 || child >= Character.Bones.Length) continue;
            if (Character.Bones[map_parent] == null || Character.Bones[map_child] == null) continue;

            Vector3 parentPos = Character.Bones[map_parent].Transform.position;
            Vector3 childPos = Character.Bones[map_child].Transform.position;

            float length = Vector3.Distance(parentPos, childPos);

            //UltiDraw.DrawLine(parentPos, childPos,boneSize, boneColor);

            UltiDraw.DrawBone(
                parentPos,
                Quaternion.FromToRotation(Vector3.forward, (childPos - parentPos).normalized),
                12.5f * boneSize * length,
                length,
                Color.grey
            ); // boneColor.Transparent(1f)
        }

        UltiDraw.End();
    }
    
    // Capsule visualization
    public void BuildCapsules(BlazePoseSkeletonBuilder skel_bp)
    {
        // 이전 캡슐 제거
        foreach (var cap in capsules)
            DestroyImmediate(cap);
        capsules.Clear();

        if (capsulePrefab == null)
        {
            capsulePrefab = GameObject.CreatePrimitive(PrimitiveType.Capsule);
            capsulePrefab.name = "CapsulePrefab";
            capsulePrefab.SetActive(true); // 템플릿용
        }

        GameObject capsuleRoot = new GameObject("Capsules");
        // 캡슐 생성
        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            GameObject capsule = Instantiate(capsulePrefab, capsuleRoot.transform);
            capsule.name = $"Capsule_{i}";
            capsule.transform.localScale = new Vector3(capsuleRadius, 0.05f, capsuleRadius);
            capsules.Add(capsule);
        }
    }

    public void EnsureCapsulesExist(BlazePoseSkeletonBuilder skel_bp)
    {
        if (capsules == null)
            capsules = new List<GameObject>();

        // 리스트 길이, null 요소까지 모두 체크해서 이상하면 재빌드
        bool needRebuild = false;

        int expectedCount = skel_bp.blazePoseBones.GetLength(0);

        if (capsules.Count != expectedCount)
        {
            needRebuild = true;
        }
        else
        {
            for (int i = 0; i < capsules.Count; i++)
            {
                if (capsules[i] == null)
                {
                    needRebuild = true;
                    break;
                }
            }
        }

        if (needRebuild)
        {
            Debug.Log("Capsules are missing or invalid — rebuilding.");
            BuildCapsules(skel_build_bp);
        }
        else
        {
            Debug.Log("Using existing capsules from Inspector.");
        }
    }


    public void UpdateCapsules(BlazePoseSkeletonBuilder skel_bp, Actor actor)
    {
        // 안전장치
        if (skel_bp == null || skel_bp.boneMap == null) return;
        if (capsules == null || capsules.Count == 0) return;

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            // boneMap에 인덱스가 없으면 그냥 스킵
            if (!skel_bp.boneMap.ContainsKey(parent) ||
                !skel_bp.boneMap.ContainsKey(child))
            {
                continue;
            }

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= actor.Bones.Length) continue;
            if (child < 0 || child >= actor.Bones.Length) continue;
            if (actor.Bones[map_parent] == null || actor.Bones[map_child] == null) continue;

            // 캡슐 null 체크 방어코드
            if (i >= capsules.Count || capsules[i] == null) continue;

            Vector3 parentPos = actor.Bones[map_parent].Transform.position;
            Vector3 childPos = actor.Bones[map_child].Transform.position;

            bool isHand = false;
            UpdateCapsuleTransform(capsules[i], parentPos, childPos, isHand);
        }
    }


    // ============================
    // ③ 캡슐 위치/회전 업데이트
    // ============================
    private void UpdateCapsuleTransform(GameObject capsule, Vector3 start, Vector3 end, bool isHand)
    {
        Vector3 offset = end - start;
        Vector3 position = start + offset / 2.0f;
        capsule.transform.position = position;
        capsule.transform.rotation = Quaternion.FromToRotation(Vector3.up, offset);

        float length = offset.magnitude;
        capsule.transform.localScale = new Vector3(capsuleRadius, length / 2.0f + 0.03f, capsuleRadius);

        if (isHand && capsule.transform.childCount > 0)
        {
            Transform hand = capsule.transform.GetChild(0);
            if (hand != null)
            {
                hand.localScale = new Vector3(capsuleRadius, 1.0f, capsuleRadius);
                hand.localRotation = Quaternion.FromToRotation(Vector3.up, offset);
                hand.position = end;
            }
        }
    }

    /// <summary>
    /// 캐릭터 T-pose 상태에서
    /// - 각 본의 기본 회전
    /// - 각 본이 바라보는 기본 방향(부모→자식)
    /// 을 한 번만 저장
    /// </summary>
    public void CaptureRestPose(BlazePoseSkeletonBuilder skel_bp)
    {
        boneRestRotations.Clear();
        boneRestDir.Clear();
        restPoseCaptured = false;

        if (Character == null || Character.Bones == null)
        {
            Debug.LogWarning("[BlazeDataExtraction] Character is null, cannot capture rest pose.");
            return;
        }

        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[BlazeDataExtraction] skel_bp / boneMap not ready.");
            return;
        }

        // 1) 각 본의 월드 기준 기본 회전 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int boneIndex = kv.Value;
            if (boneIndex < 0 || boneIndex >= Character.Bones.Length) continue;

            Transform t = Character.Bones[boneIndex].Transform;
            boneRestRotations[boneIndex] = t.rotation;
        }

        // 2) 각 본이 바라보는 방향 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue; // Blaze joint는 방향을 정의X

            if (!skel_bp.boneMap.ContainsKey(childBlaze))
                continue; // 자식 Blaze가 매핑돼 있지 않으면 스킵

            int childBone = skel_bp.boneMap[childBlaze];

            Transform tParent = Character.Bones[parentBone].Transform;
            Transform tChild = Character.Bones[childBone].Transform;

            Vector3 dir = tChild.position - tParent.position;
            if (dir.sqrMagnitude < 1e-6f) continue;
            dir.Normalize();

            boneRestDir[parentBone] = dir;
        }


        // [추가] T포즈에서 발 뼈가 발바닥(캐릭터 최상위 오브젝트의 높이)보다 얼마나 위에 있는지 저장
        float restFoot = LowestFootBoneY(skel_bp);
        if (restFoot < float.MaxValue)
        {
            soleMargin = Mathf.Max(0f, restFoot - Character.transform.position.y);
            Debug.Log($"[BlazeDataExtraction] 발 뼈~발바닥 높이: {soleMargin:F3}");
        }

        restPoseCaptured = true;
        Debug.Log("[BlazeDataExtraction] Rest pose captured.");
    }


    protected override void Feed()
    {
        // Vector3 vector = _BlazeMotionData.frameDict[0][0];
        // Debug.Log("see " + vector);
        if (b_play)
        {

            // import single data from csvList;
            if (Frame == StartFrame)
            {
                // [수정] csvFileName이 있으면 그 파일을 바로 불러오고, 없으면 기존처럼 폴더에서 선택한 파일
                if (!string.IsNullOrEmpty(csvFileName))
                    _BlazeMotionData.ImportCSVFile(Path.Combine(Application.dataPath, "MotionCSV", csvFileName), 1.0f);
                else
                    _BlazeMotionData.ImportCSVData(_BlazeMotionData.selectedData, 1.0f);
                EnsureMapping();   // [추가] 본 매핑 확인 및 재생성
                // [수정] 캡슐을 쓸 때만 생성 (끄면 발밑의 흰 캡슐이 생기지 않음)
                if (useCapsules) EnsureCapsulesExist(skel_build_bp);
            }

            // initialize the data
            // [추가] EndFrame을 지나면 멈춤 (EndFrame이 0이면 끝까지)
            if (Frame >= _BlazeMotionData.frameDict.Count || (EndFrame > 0 && Frame > EndFrame))
            {
                b_play = false;
                return;
            }
            else
            {
                Vector3[] currentPose = _BlazeMotionData.frameDict[Frame].ToArray();

                //Debug.Log($" Frame : {Frame} , currentPose {currentPose[0]} / {currentPose.Length}");
                UpdateBlazePose(skel_build_bp, currentPose);
                
                // [수정] 1프레임씩이 아니라 FrameStep만큼 넘김
                // (이 스크립트는 1초에 30번 실행되므로, 60fps CSV는 2프레임씩 넘겨야 원래 속도)
                Frame += Mathf.Max(1, FrameStep);
            }
        }

    }
    protected override void Read()
    {
    }
    protected override void Postprocess()
    { }
    protected override void OnGUIDerived()
    { }
    protected override void OnRenderObjectDerived()
    {
        //DrawBlazeSkel(skel_build_bp, bone_size, Color.cyan);
    }

    
    [CustomEditor(typeof(BlazeDataExtraction), true)]
    public class BlazeDataExtraction_Editor : Editor
    {
        public BlazeDataExtraction Target;
        public void Awake()
        {
            Target = (BlazeDataExtraction)target;
            //Target.is_random = true;
            Target.skel_build_bp = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        }
        public override void OnInspectorGUI()
        {
            Inspector();
        }
        private void Inspector()
        {
            Utility.ResetGUIColor();
            Utility.SetGUIColor(UltiDraw.LightGrey);

            // Assigning Target Avatar
            EditorGUILayout.BeginVertical();
            Target.Character = (Actor)EditorGUILayout.ObjectField("Source Actor", Target.Character, typeof(Actor), true);
            EditorGUILayout.EndVertical();

            if (Target._BlazeMotionData != null)
            {
                //BlazeData
                Target._BlazeMotionData.MotionCSVFile_Inspector(Target.Character);
            }

            Target.human_size_scale = EditorGUILayout.FloatField("human_scale", Target.human_size_scale);

            // [추가] 재생 구간과 속도를 Inspector에서 바꿀 수 있게
            EditorGUILayout.Space(5);
            Target.StartFrame = EditorGUILayout.IntField("Start Frame", Target.StartFrame);
            Target.EndFrame = EditorGUILayout.IntField("End Frame (0 = 끝까지)", Target.EndFrame);
            Target.FrameStep = EditorGUILayout.IntField("Frame Step (60fps CSV = 2)", Target.FrameStep);
            Target.y_offset = EditorGUILayout.FloatField("Y Offset (발 높이 맞추기)", Target.y_offset);
            Target.useCapsules = EditorGUILayout.Toggle("흰 캡슐 표시", Target.useCapsules);
            EditorGUILayout.Space(5);
            Target.csvFileName = EditorGUILayout.TextField("CSV 파일 이름 (MotionCSV)", Target.csvFileName);
            Target.autoScale = EditorGUILayout.Toggle("human_scale 자동 계산", Target.autoScale);
            Target.autoGround = EditorGUILayout.Toggle("발 높이 자동 맞춤", Target.autoGround);
            Target.floorY = EditorGUILayout.FloatField("바닥 높이 (floorY)", Target.floorY);
            Target.preventPenetration = EditorGUILayout.Toggle("바닥 뚫림 방지", Target.preventPenetration);
            EditorGUILayout.LabelField("Current Frame", Target.Frame.ToString());

            EditorGUILayout.Space(10);

            // play button
            if (Utility.GUIButton("reset & play animation", Color.white, Color.red))
            {
                if (Target.Character != null)
                {
                    Animator anim = Target.Character.GetComponentInChildren<Animator>();

                    if (anim != null && anim.isHuman)
                    {
                        // 휴머노이드 캐릭터라면 자동 Humanoid 매핑 사용
                        Target.skel_build_bp.BuildHumanoidMapping(Target.Character, anim);
                    }
                    else
                    {
                        // [추가] 왜 Humanoid 매핑을 못 쓰는지 알려줌
                        Debug.LogWarning(anim == null
                            ? "[BlazeDataExtraction] 캐릭터에서 Animator를 찾지 못했습니다."
                            : "[BlazeDataExtraction] Animator가 Humanoid가 아닙니다 (Avatar 확인 필요).");
                        // 아니면 기존 매핑 사용
                        Target.skel_build_bp.BuildMapping(Target.Character);
                    }

                }

                Target.warned = false;
                Target.Frame = Target.StartFrame;
                Target.b_play = true;
            }

            // [추가] 씬에 있는 모든 BlazeDataExtraction을 같은 설정으로 동시에 재생
            EditorGUILayout.Space(5);
            if (Utility.GUIButton("모든 캐릭터 동시 재생 (이 설정으로)", Color.white, Color.blue))
            {
                if (!Application.isPlaying)
                {
                    Debug.LogWarning("[BlazeDataExtraction] ▶ Play를 누른 뒤에 사용하세요.");
                }
                else
                {
                    BlazeDataExtraction[] all = FindObjectsOfType<BlazeDataExtraction>();
                    foreach (var b in all)
                    {
                        // 재생 구간·속도·자동 맞춤 설정을 지금 이 오브젝트와 같게 맞춤
                        b.StartFrame = Target.StartFrame;
                        b.EndFrame = Target.EndFrame;
                        b.FrameStep = Target.FrameStep;
                        b.autoScale = Target.autoScale;
                        b.autoGround = Target.autoGround;
                        b.floorY = Target.floorY;
                        b.preventPenetration = Target.preventPenetration;
                        b.StartPlayback();
                    }
                    Debug.Log($"[BlazeDataExtraction] {all.Length}개 캐릭터 동시 재생 시작");
                }
            }

            // [추가] Inspector에서 바꾼 값(Source Actor, CSV 파일 이름, 위치 등)이 씬에 저장되도록 표시
            if (GUI.changed && !Application.isPlaying)
            {
                EditorUtility.SetDirty(Target);
                UnityEditor.SceneManagement.EditorSceneManager.MarkSceneDirty(Target.gameObject.scene);
            }

        }

    }
}
